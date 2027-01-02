"""Shared quantization, episode checkpoints and paired reports for the standalone evaluators."""
from __future__ import annotations

import errno
import hashlib
from itertools import chain
import json
from pathlib import Path
import signal
from statistics import fmean, median
from time import perf_counter, sleep

from embodiq.core.compare import compare_mappings, compare_runs
from embodiq.core.validator import validate_pair
from embodiq.quant.catalog import STANDARD_METHODS
from embodiq.runner import _atomic as _write_once

METHODS = ("fp16", "fp8", "smoothquant", "quantvla", "qvla", "eaqvla", "quarot", "nf4", "hqq", "rtn")
CALIBRATED_METHODS = frozenset({"smoothquant", "quantvla", "qvla", "eaqvla"})
BENCHMARK_LABELS = {
    "liberoplus": "LIBERO-Plus", "maniskill3": "ManiSkill3", "simpler": "SIMPLER", "robocasa": "RoboCasa",
}
MIN_WEIGHTS = 65_536
EXCLUDED = ("lm_head", "embed", "norm")
interrupted = False


def _atomic(path, data):
    """bosfs2 can return EBUSY on replace while a progress reader holds the old file.

    Always retry the atomic operation with the same payload. Never truncate the
    published checkpoint or rerun a completed rollout to work around contention.
    """
    for attempt in range(10):
        try:
            return _write_once(path, data)
        except OSError as exc:
            if attempt == 9 or exc.errno not in (errno.EBUSY, errno.EAGAIN, errno.ESTALE, errno.ETXTBSY, errno.ENOENT, errno.EIO):
                raise
            if attempt == 0:
                print(f"Retrying busy checkpoint {path}: {exc.strerror}", flush=True)
            sleep(min(2, .05 * 2 ** attempt))


def _interrupt(signum, frame):
    global interrupted
    interrupted = True


def check_stop(stop_file, step=0):
    if interrupted or (step % 25 == 0 and stop_file and Path(stop_file).exists()):
        raise SystemExit(130)


def add_arguments(parser, *, trials, checkpoint=None):
    parser.add_argument("--checkpoint", default=checkpoint)
    parser.add_argument("--tasks", help="Comma-separated task IDs (default all)")
    parser.add_argument("--trials", type=int, default=trials)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quant", choices=METHODS, default="fp16")
    parser.add_argument("--gpu-label", type=int, default=0, help="Filename label only")
    parser.add_argument("--stop-file", type=Path, metavar="PATH")
    parser.add_argument("--out", type=Path, required=True, help="Method directory, or its parent for aggregation")
    parser.add_argument("--aggregate-report", type=Path, metavar="JSON", help="Compare each method with fp16 and exit")


def _collect_activations(policy, names, calibrate_fn, max_rows: int = 384):
    import torch

    if calibrate_fn is None:
        return {}
    buckets = {name: [] for name in names}
    counts = {name: 0 for name in names}
    handles = []

    def make_hook(name):
        def _hook(_mod, args):
            if not args or not torch.is_tensor(args[0]) or counts[name] >= max_rows:
                return
            x = args[0].detach()
            if x.numel() == 0:
                return
            flat = x.reshape(-1, x.shape[-1])
            if flat.shape[0] > 32:
                stride = max(1, flat.shape[0] // 32)
                flat = flat[::stride][:32]
            need = max_rows - counts[name]
            # Copy CPU views too: a view could retain an entire sequence or
            # alias a buffer the policy reuses on the next query.
            chunk = flat[:need].to(device="cpu", dtype=torch.float32, copy=True)
            buckets[name].append(chunk)
            counts[name] += int(chunk.shape[0])
        return _hook

    try:
        for name in names:
            handles.append(policy.get_submodule(name).register_forward_pre_hook(make_hook(name)))
        with torch.inference_mode():
            calibrate_fn()
    finally:
        for h in handles:
            h.remove()
    return {name: torch.cat(chunks, dim=0) for name, chunks in buckets.items() if chunks}


def quantize(policy, method: str, excluded=EXCLUDED, calibrate_fn=None) -> int:
    if method == "fp16":
        return 0
    if method not in METHODS:
        raise KeyError(f"Unsupported quantization method: {method}")

    from torch import nn
    from embodiq.quant.fp8 import FP8Linear
    from embodiq.quant.smoothquant import SmoothQuantLinear
    from embodiq.quant.vla_methods import (
        EaqVLALinear, HQQLinear, NF4Linear, QVLALinear, QuaRotLinear, QuantVLALinear, RTNLinear,
    )

    names = [name for name, layer in policy.named_modules()
             if name and isinstance(layer, nn.Linear) and layer.weight.numel() >= MIN_WEIGHTS
             and not any(part in name for part in excluded)]
    calib = {}
    if method in CALIBRATED_METHODS and names:
        calib = _collect_activations(policy, names, calibrate_fn)
        if not calib:
            raise ValueError(f"{method} requires warmup activations for eligible linear layers")
        # Training-only branches and unused experts have no activation scale.
        # Leave them at native precision. Never substitute FP8 under a W8A8 label.
        print(f"{method} warmup covered {len(calib)}/{len(names)} eligible layers", flush=True)
        names = list(calib)
    simple_factory = {
        "fp8": FP8Linear, "rtn": RTNLinear, "hqq": HQQLinear,
        "nf4": NF4Linear, "quarot": QuaRotLinear,
    }
    calib_factory = {
        "smoothquant": SmoothQuantLinear, "quantvla": QuantVLALinear,
        "qvla": QVLALinear, "eaqvla": EaqVLALinear,
    }
    for name in names:
        check_stop(None)
        parent, _, attr = name.rpartition(".")
        module = policy.get_submodule(parent) if parent else policy
        layer = getattr(module, attr)
        if method in simple_factory:
            packed = simple_factory[method](layer)
        else:
            packed = calib_factory[method](layer, inputs=calib.pop(name))
        # LeRobot attention reads proj.weight.dtype before calling proj(x).
        if not hasattr(packed, "weight"):
            packed.register_buffer("weight", layer.weight.new_empty(0), persistent=False)
        setattr(module, attr, packed.eval())
    return len(names)


def checkpoint_digest(checkpoint):
    """Cache local weight hashes across workers, retaining the original single-file digest."""
    from embodiq.pipeline import HashCache

    root = Path(checkpoint)
    files = [*root.glob("model*.safetensors"), *root.glob("pytorch_model*.bin")]
    if not files:  # e.g. a Hub ID
        return None
    cache = HashCache()
    hashes = {path.name: cache.digest(path)[0] for path in files}
    cache.save()
    if len(hashes) == 1:
        return next(iter(hashes.values()))
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def load_lerobot_policy(cls, args):
    """Load local π checkpoints strictly, including their declared tied embeddings.

    LeRobot 0.4.4's π loader catches weight-loading errors and still returns
    the model. A failed load must instead interrupt the job before scoring.
    """
    path = Path(args.checkpoint) / "model.safetensors"
    if (args.model not in {"pi0", "pi05", "pi0_fast"} or not path.is_file()
            or not hasattr(cls, "_fix_pytorch_state_dict_keys")):
        return cls.from_pretrained(args.checkpoint)
    from lerobot.configs.policies import PreTrainedConfig
    from safetensors import safe_open
    from transformers.modeling_utils import no_init_weights

    config = PreTrainedConfig.from_pretrained(args.checkpoint, local_files_only=True)
    if config.type != args.model:
        raise ValueError(f"Expected {args.model}, got {config.type} in {args.checkpoint}")
    # Do not initialize several GiB of random weights for each concurrent
    # worker. Strict loading below fills all parameters before inference.
    with no_init_weights():
        policy = cls(config)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        saved = {k: source.get_tensor(k) for k in source.keys()}
        aliases = source.metadata() or {}
    fixed = policy._fix_pytorch_state_dict_keys(saved, config)
    weights = {k if k.startswith("model.") else f"model.{k}": v for k, v in fixed.items()}
    for key in policy.state_dict().keys() - weights.keys():
        target = aliases.get(key)
        if target in weights:
            weights[key] = weights[target]
    policy.load_state_dict(weights, strict=True)
    print(f"{args.model}: loaded {len(weights)} tensors from {path}", flush=True)
    return policy


def run_identity(doc):
    return (doc["policy"]["family"], doc["policy"]["checkpoint"], doc["protocol"]["seed_base"],
            doc["quant"].get("checkpoint_sha256"))


def run_protocol(doc):
    # Pre-benchmark LeRobot runs were ordinary LIBERO. Only protocol
    # declarations matter here, never environment versions or quant metadata.
    return {"benchmark": "libero", **doc["protocol"]}


def episode_start(ep):
    aux = ep["aux"]
    return (aux["initial_state_sha256"], ep["seed"],
            aux.get("liberoplus", {}).get("category", aux.get("category")), aux.get("env_id"))


def task_complete(doc):
    episodes = doc.get("episodes", [])
    expected = doc.get("protocol", {}).get("num_trials_per_task", doc.get("total_episodes", 0))
    return (not doc.get("partial") and doc.get("run", {}).get("status") == "ok"
            and expected > 0 and len(episodes) == expected == doc.get("total_episodes")
            and all(ep.get("episode_idx") == i for i, ep in enumerate(episodes)))


def _pending(args, tasks):
    """Find prior work across GPU labels before loading a policy or starting a simulator."""
    pending = {}
    folder = args.out / args.suite
    identity = (args.model, args.checkpoint, args.seed, args.checkpoint_sha256)
    for tid in tasks:
        paths = list(folder.glob(f"gpu*_task{tid}_results.json"))
        if len(paths) > 1:
            raise ValueError(f"Duplicate results for task {tid} in {folder}")
        # Continue writing the original file even if a restarted task moved to another GPU.
        path = paths[0] if paths else folder / f"gpu{args.gpu_label}_task{tid}_results.json"
        try:
            doc = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            doc = {}
        episodes = doc.get("episodes", [])
        if not episodes:
            pending[tid] = (path, None)
            continue

        protocol = doc["protocol"]
        if (run_identity(doc) != identity or doc["task_suite"] != args.suite or doc["task_id"] != tid
                or doc["quant"]["method"] != args.quant or protocol["num_trials_per_task"] != args.trials
                or protocol.get("benchmark", "libero") != args.benchmark
                or protocol.get("manifest_sha256") != getattr(args, "manifest_sha256", None)
                or (hasattr(args, "max_steps") and protocol["max_steps"] != args.max_steps)):
            raise ValueError(f"Incompatible run in {path}. Use a separate output directory.")
        if task_complete(doc):
            print(f"Skipping completed {path}", flush=True)
            continue
        valid = (len(episodes) < args.trials and doc["run"]["status"] == "ok"
                 and all(ep["episode_idx"] == i and ep["seed"] == args.seed + i
                         for i, ep in enumerate(episodes)))
        pending[tid] = (path, doc if valid else None)
    return pending


def run_pending(args, tasks, evaluate, digest=checkpoint_digest):
    global interrupted
    interrupted = False
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        check_stop(args.stop_file)
        args.checkpoint_sha256 = digest(args.checkpoint)
        # Choose the warmup before filtering committed tasks, so a resumed
        # shard uses the same calibration trajectory as its original run.
        tasks = list(tasks)
        args.calibration_task_id = next(iter(tasks), None)
        pending = _pending(args, tasks)
        check_stop(args.stop_file)
        if pending:
            evaluate(args, pending)
        check_stop(args.stop_file)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        interrupted = False


def task_options(args, spec, policy, count, excluded, protocol_name, **protocol):
    import numpy as np
    import torch
    from embodiq.core.types import GripperConvention, MemoryReport

    if args.quant != "fp16" and not count:
        raise ValueError("No eligible linear layers to quantize")
    weights = sum(t.nbytes for t in chain(policy.parameters(), policy.buffers()))
    method = STANDARD_METHODS[args.quant]
    print(f"{args.model} {args.quant}, {count} quantized layers", flush=True)
    return dict(
        task_suite=args.suite, spec=spec, gpu_id=args.gpu_label, protocol_name=protocol_name,
        protocol_fields={
            "benchmark": args.benchmark, "env_resolution": spec.env_resolution,
            "num_trials_per_task": args.trials, "seed_base": args.seed,
            "episode_seed_fn": "seed_base + episode_idx", "reseed_each_episode": True,
            "replan_steps": spec.default_replan_steps,
            "binarize_gripper": spec.gripper == GripperConvention.ENV_NATIVE_BINARIZED, **protocol,
        },
        quant={"method": args.quant, "quantized_layers": count, "kernel": "pytorch",
               "checkpoint_sha256": args.checkpoint_sha256,
               "w_bits": method["weight_bits"], "group_size": method["group_size"],
               "scope": ["linear"] if count else [],
               "calibration_source": "closed_loop_warmup" if (count and args.quant in CALIBRATED_METHODS) else "none",
               **({"calibration_task_id": args.calibration_task_id} if args.quant in CALIBRATED_METHODS else {}),
               "min_weight_numel": MIN_WEIGHTS, "excluded_modules": excluded},
        memory=MemoryReport(weights_bytes=weights),
        env_versions={"torch": torch.__version__, "numpy": np.__version__},
    )


def run_episodes(args, result, checkpoint, rollout):
    """Commit only returned episodes. A stop during rollout leaves the last atomic file intact."""
    import torch
    from embodiq.core.resume import rebuild_accumulator
    from embodiq.core.types import EpisodeRecord

    path, saved = checkpoint
    if saved:
        for ep in saved["episodes"]:
            fields = {k: v for k, v in ep.items() if k not in ("success", "steps", "query_p50_ms")}
            result.episodes.append(EpisodeRecord.from_dict(fields))
        rebuild_accumulator(saved, result.latency)
        result.start_time = saved["start_time"]
        result.duration = saved["duration"]
        print(f"Resuming task {result.task_id} from episode {len(result.episodes)}/{args.trials}", flush=True)

    hardware = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    start = perf_counter() - result.duration
    for i in range(len(result.episodes), args.trials):
        check_stop(args.stop_file)
        record = rollout(i)
        result.episodes.append(record)
        result.latency.queries.extend(record.query_latency_s)
        result.latency.add_env_steps(record.env_steps, record.env_step_s_total)
        result.duration = perf_counter() - start
        data = result.to_dict()
        data["partial"] = len(data["episodes"]) < args.trials
        data["run"].update(device=hardware, weights_mib=result.memory.weights_bytes / 2**20)
        for ep in data["episodes"]:
            latencies = ep["query_latency_s"]
            ep.update(success=ep["status"] == "success", steps=ep["env_steps"],
                      query_p50_ms=median(latencies) * 1000 if latencies else None)
        _atomic(path, data)
        print(f"{result.task_suite} task {result.task_id} trial {i}: {record.status.value}", flush=True)


def _compare(baseline, variant, baseline_dir, variant_dir):
    """Reuse validated task documents on object storage instead of rereading FP16 per arm."""
    for folder in (baseline_dir, variant_dir):
        if (folder / "meta.json").is_file() or (folder / "quant_reports").is_dir():
            return compare_runs(baseline_dir, variant_dir)

    def outcomes(docs):
        return {(doc["task_suite"], doc["task_id"], ep["episode_idx"]): ep["status"] == "success"
                for doc in docs for ep in doc["episodes"]}

    left, right = outcomes(baseline), outcomes(variant)
    result = compare_mappings(left, right)
    result["validation"] = validate_pair(baseline, variant, left, right)
    result["sources"] = {"baseline": str(baseline_dir), "variant": str(variant_dir)}
    return result


def aggregate(args):
    """Publish one suite at a time, using exactly the same episode keys and starts in every arm."""
    root = args.out
    files = {d.name: sorted((d / args.suite).glob("gpu*_task*_results.json"))
             for d in sorted(root.iterdir(), key=lambda p: (p.name != "fp16", p.name)) if d.is_dir()}
    if not files.get("fp16"):
        raise ValueError(f"No fp16 task results for {args.suite} in {root}")
    # compare_runs recursively discovers every *_results.json under each input.
    multi = any(p.parent.name != args.suite for p in root.glob("*/*/gpu*_task*_results.json"))
    scope = args.suite if multi else ""
    fp16_dir = root / "fp16" / scope
    baseline = json.loads(files["fp16"][0].read_text())
    identity = run_identity(baseline)
    model, checkpoint, seed, checkpoint_sha = identity
    protocol = run_protocol(baseline)
    benchmark = protocol["benchmark"]
    if benchmark != args.benchmark:
        raise ValueError(f"Incompatible benchmark: expected {args.benchmark}, got {benchmark}")
    column = {"maniskill3": "maniskill3_rigid", "simpler": args.suite, "robocasa": args.suite}.get(benchmark)
    tasks, fp16_docs = [], []
    groups, paired, rows, starts = {}, {}, [], {}
    for method, paths in files.items():
        if not paths:
            continue
        episodes, docs = [], []
        seen = set()
        for path in paths:
            doc = baseline if path == files["fp16"][0] else json.loads(path.read_text())
            tid = doc["task_id"]
            if (not task_complete(doc) or run_identity(doc) != identity or doc["task_suite"] != args.suite
                    or run_protocol(doc) != protocol or tid in seen
                    or (method in STANDARD_METHODS and doc["quant"]["method"] != method)):
                raise ValueError(f"Incompatible or incomplete task in {path}")
            seen.add(tid)
            docs.append(doc)
            if method == "fp16":
                tasks.append(tid)
                fp16_docs.append(doc)
            for ep in doc["episodes"]:
                key = (tid, ep["episode_idx"])
                start = episode_start(ep)
                sha, _, category, env_id = start
                if method == "fp16":
                    starts[key] = start
                elif starts.get(key) != start:
                    raise ValueError(f"{method} task {tid} episode {key[1]} has a different initial state, seed, category or env_id")
                row = {"method": method, "task_id": tid, "task_description": doc["task_description"],
                       "episode_idx": key[1], "success": ep["status"] == "success",
                       "steps": ep["env_steps"], "init_sha": sha}
                if category:
                    row["category"] = category
                if env_id:
                    row["env_id"] = env_id
                rows.append(row)
                episodes.append(ep)
        if method != "fp16":
            paired[method] = _compare(fp16_docs, docs, fp16_dir, root / method / scope)
            validation = paired[method]["validation"]
            if validation["status"] == "INVALID":
                raise ValueError(f"Unpaired or invalid {method} results for {args.suite}")
            if model in ("pi0", "pi05") and benchmark == "libero":
                def camera_modes(arm):
                    return {d["policy"].get("extra", {}).get("empty_camera_handling") for d in arm}

                if camera_modes(fp16_docs) != camera_modes(docs):
                    validation["warnings"].append(
                        "Empty-camera handling differs or was unrecorded in the legacy arm. "
                        "Matching simulator starts do not establish identical policy inputs.")
        n = len(episodes)
        success = sum(ep["status"] == "success" for ep in episodes)
        score = {"n": n, "success": success, "sr": success / n}
        latencies = [s for ep in episodes for s in ep["query_latency_s"]]
        groups[method] = {
            "label": STANDARD_METHODS.get(method, {}).get("label", method),
            **score,
            "mean_env_steps": fmean(ep["env_steps"] for ep in episodes),
            "query_p50_ms": median(latencies) * 1000 if latencies else None,
            "weights_mib": doc["run"].get("weights_mib"),
        }
        if camera_mode := doc["policy"].get("extra", {}).get("empty_camera_handling"):
            groups[method]["empty_camera_handling"] = camera_mode
        if method in CALIBRATED_METHODS:
            groups[method]["calibration_source"] = doc["quant"].get("calibration_source")
            groups[method]["calibration_task_ids"] = sorted({
                d["quant"]["calibration_task_id"] for d in docs if "calibration_task_id" in d["quant"]
            })
        if column:
            groups[method]["suite_scores"] = {column: score}
    report = {
        "schema": "closed_loop_v1", "status": "completed",
        "benchmark": BENCHMARK_LABELS.get(benchmark, benchmark),
        "task_suite": args.suite, "model": model, "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_sha,
        "device": baseline["run"].get("device"), "tasks": sorted(tasks), "trials_per_task": baseline["total_episodes"],
        "seed": seed, "protocol": protocol, "groups": groups, "paired_comparisons": paired, "episode_rows": rows,
    }
    _atomic(args.aggregate_report, report)
    print(f"Wrote {args.aggregate_report} with {len(groups)} methods")
