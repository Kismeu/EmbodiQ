"""Run one VLA-Adapter suite end to end and emit per-task result JSON.

One worker owns one suite, because VLA-Adapter ships a DIFFERENT checkpoint per
suite -- so a worker that hopped between suites would reload a 3 GB model every
10 tasks for nothing. Four suites across four GPUs is naturally balanced.

    python -m embodiq.entry.run_adapter --suite libero_spatial --gpu 0 \
        --quant fp16 --trials 50 --out results/<run_id>
"""

from __future__ import annotations

# must precede anything that imports tensorflow
from embodiq.backends.compat import tf_cpu_guard

tf_cpu_guard.apply()

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

from embodiq.benchmarks.registry import get_benchmark  # noqa: E402
from embodiq.quant.catalog import ACTIVATION_METHODS  # noqa: E402
from embodiq.quant.registry import METHODS  # noqa: E402

warnings.filterwarnings("ignore")

# Resolved from this file, not hardcoded: the project directory was renamed on
# 2026-09-20 and a literal here is what killed the running pipeline. The
# compatibility symlink keeps string paths working, but rglob()/resolve() return
# the canonical path, so anything comparing against a literal still breaks.
EMB_ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = Path(__file__).resolve().parents[1]
# Where the VLA-Adapter Pro checkpoints actually live. EMB_ROOT/checkpoints has
# never existed, so the default always failed and every real invocation passed
# --checkpoint by hand. Overridable with EMBODIQ_CKPT_ROOT.
CKPT_ROOT = Path(os.environ.get("EMBODIQ_CKPT_ROOT", "/data/jyc/data/VLA-Adapter"))
SUITE_TO_CKPT = {
    "libero_spatial": "LIBERO-Spatial-Pro",
    "libero_object": "LIBERO-Object-Pro",
    "libero_goal": "LIBERO-Goal-Pro",
    "libero_10": "LIBERO-Long-Pro",
}

# The module range for the 1.4 main matrix, one list per model, SHARED by
# rtn/awq/hsa. Protocol section 6: the three methods must cover the same range,
# or the 48-cell table is a collage of whichever range scored best. The per-model
# asymmetry (OpenVLA llm-only) is deliberate and reported alongside
# quantized_param_fraction reports the share of model parameters quantized.
MODEL_SCOPES = {
    "openvla": ["llm"],
    "vla_adapter": ["llm", "vision_dino", "vision_siglip", "projector", "action_head"],
    "fastwam": ["video_dit", "action_dit"],
}

QUANT_PRESETS = {
    "fp16": None,
    # RTN with the most quantization-sensitive layers kept in bf16 (--keep-bf16 from
    # tools/layer_sensitivity.py); its own method row, reported as "rtn_mixed".
    "rtn_mixed": {"method": "rtn", "mixed": True},
    # Supplementary experiment: public-AWQ-style language-only adaptation.
    # It is intentionally outside the formal shared-scope matrix.
    "awq-llm": {"method": "awq", "scopes": ["llm"]},
    # Supplementary scope rows, not part of the main matrix.
    "rtn-llm": {"method": "rtn", "scopes": ["llm"]},
    "rtn-all": {"method": "rtn", "scopes": ["llm", "vision_dino", "vision_siglip",
                                            "projector", "action_head"]},
}


def _git_sha(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _detect_contention(device_index: int) -> dict:
    """Is another process sharing this GPU?

    Contention does not affect success rate, but it inflates latency by up to
    2.2x (measured). Recording it per result file means the aggregator can keep
    contended rows out of the latency table without discarding their SR.
    """
    try:
        import pynvml
        from embodiq.core.memory import nvml_device_index

        pynvml.nvmlInit()
        physical_index = nvml_device_index(device_index)
        h = pynvml.nvmlDeviceGetHandleByIndex(physical_index)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        import os

        others = [p for p in procs if p.pid != os.getpid()]
        return {
            "contended": bool(others),
            "nvml_device_index": physical_index,
            "n_other_procs": len(others),
            "other_mem_gib": round(sum(p.usedGpuMemory or 0 for p in others) / 2**30, 2),
        }
    except Exception:
        return {"contended": None, "n_other_procs": None}


def _versions() -> dict:
    import numpy, torch

    out = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": numpy.__version__}
    # transformers is a model dependency: absent from the evaluator-only env (remote policies)
    for mod in ("transformers", "mujoco", "robosuite"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "?"
    return out


def policy_class(model: str, repo: Path):
    """Put the model's source checkout on the path and import its Policy class.

    Both Prismatic repositories export experiments/prismatic. A worker may load
    only one repository, and must reject already-imported conflicting modules.
    """
    for name in ("experiments", "prismatic"):
        module = sys.modules.get(name)
        paths = list(getattr(module, "__path__", [])) if module else []
        if paths and any(not Path(p).resolve().is_relative_to(repo.resolve()) for p in paths):
            raise ValueError(f"{name} already imported from another repo; start a fresh worker")
    sys.path.insert(0, str(repo.resolve()))
    if model == "openvla":
        from embodiq.backends.openvla.policy import OpenVLAPolicy
        return OpenVLAPolicy
    if model == "fastwam":
        from embodiq.backends.fastwam.policy import FastWAMPolicy
        return FastWAMPolicy
    from embodiq.backends.adapter.policy import VLAAdapterPolicy
    return VLAAdapterPolicy


def env_factory(model: str):
    return get_benchmark("libero").factory(model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("vla_adapter", "openvla", "fastwam", "remote"), default="vla_adapter",
                    help="remote: a policy served elsewhere (embodiq.remote), see --remote-uri")
    ap.add_argument("--remote-uri", help="websocket of the policy server, e.g. ws://host:8000")
    ap.add_argument("--remote-format", default="openpi_libero", choices=("openpi_libero", "embodiq"),
                    help="observation layout sent to the server (embodiq.remote.client)")
    ap.add_argument("--remote-replan-steps", type=int,
                    help="actions executed per query (default: the server's replan_steps, else its chunk length)")
    ap.add_argument("--remote-model-id", help="name recorded for the served model (default: from its metadata)")
    ap.add_argument("--remote-label", default="as-served",
                    help="the served model's precision / compression, recorded as the condition (e.g. awq-w4g128)")
    ap.add_argument("--checkpoint", type=Path, help="explicit checkpoint directory")
    ap.add_argument("--repo-root", type=Path, help="native model source checkout")
    ap.add_argument("--dataset-stats", type=Path, help="FastWAM dataset statistics JSON")
    ap.add_argument("--compile-action-infer", action="store_true", help="FastWAM compiled inference (off for functional validation)")
    ap.add_argument("--fastwam-mode", default="first_frame", choices=("first_frame", "idm"),
                    help="FastWAM temporal prediction: 'idm' denoises future frames with "
                         "the video DiT first (needs the optional-IDM checkpoint); "
                         "'first_frame' skips it. The main matrix is first_frame.")
    ap.add_argument("--seed", type=int, help="override protocol seed explicitly")
    ap.add_argument("--suite", required=True, choices=sorted(SUITE_TO_CKPT))
    ap.add_argument("--gpu", type=int, default=0)
    presets = {name: {"method": name} for name in METHODS} | QUANT_PRESETS
    ap.add_argument("--quant", default="fp16", choices=sorted(presets))
    ap.add_argument("--quant-calibration", type=Path, help="torch.save of per-layer inputs or ActivationCollector.export()")
    ap.add_argument("--quant-options", type=json.loads, default={}, help="method options as JSON (damp, alpha, dynamic)")
    ap.add_argument("--cuda-graphs", action="store_true",
                    help="VLA-Adapter: record fixed-shape blocks as CUDA graphs (same actions, less CPU)")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic CUDA algorithms only (embodiq.core.determinism); "
                         "raises if an operation has none")
    ap.add_argument("--kernel", default="tinygemm", choices=("tinygemm", "triton"),
                    help="int4 kernel: tinygemm (all results so far) or the fused Triton kernel")
    ap.add_argument("--keep-bf16", type=Path,
                    help="JSON list of layer names kept in bf16 (mixed precision; see tools/layer_sensitivity.py)")
    ap.add_argument("--quant-artifact", type=Path,
                    help="AWQ/HSA artifact from 1.2/1.3 (embodiq/quant-artifact/1); "
                         "required for --quant awq|hsa, rejected otherwise")
    ap.add_argument("--hsa-rho", type=float, default=0.01,
                    help="HSA residual budget: share of input channels kept in "
                         "high precision (default 0.01)")
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--inference-delay", default="none", choices=("none", "blocking", "async"),
                    help="put inference time into the loop (core.rollout.InferenceDelay): the robot holds "
                         "still (blocking) or keeps executing its previous chunk (async) while the model computes")
    ap.add_argument("--latency-ms", type=float, help="the inference time to simulate, per query")
    ap.add_argument("--control-hz", type=float, default=20.0, help="control frequency (LIBERO: 20 Hz)")
    ap.add_argument("--benchmark", default="libero", choices=("libero", "liberoplus"),
                    help="liberoplus: perturbed tasks of a frozen subset (embodiq.benchmarks.liberoplus)")
    ap.add_argument("--benchmark-manifest", type=Path,
                    help="LIBERO-plus subset manifest (tools/make_liberoplus_subset.py)")
    ap.add_argument("--liberoplus-root", type=Path, help="LIBERO-plus checkout (default $EMB_ROOT/LIBERO-plus)")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--tasks", default="", help="comma-separated task ids; default all")
    ap.add_argument("--claim-tasks", action="store_true",
                    help="several evaluators share --out: each task is run by whichever claims it first")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint-root", type=Path, default=CKPT_ROOT,
                    help="directory containing the four LIBERO-*-Pro checkpoints")
    ap.add_argument("--save-videos", action="store_true",
                    help="deprecated alias of --record all")
    ap.add_argument("--record", choices=("off", "failures", "all"), default=None,
                    help="diagnostic recording: video + replayable trace per episode "
                         "under <out>/episodes; 'failures' keeps only unsuccessful ones")
    ap.add_argument("--checkpoint-every", type=int, default=1,
                    help="write an in-flight checkpoint every N episodes so a stop "
                         "costs N episodes instead of a whole task (0 disables)")
    args = ap.parse_args(argv)
    liberoplus = None
    if args.benchmark == "liberoplus":
        adapter = get_benchmark(args.benchmark)
        if args.benchmark_manifest is None:
            ap.error("--benchmark liberoplus requires --benchmark-manifest")
        args.protocol = args.protocol or adapter.protocol
        if args.protocol != adapter.protocol or args.trials != 1:
            ap.error(f"--benchmark liberoplus runs protocol {adapter.protocol} with --trials 1")
        # Select LIBERO-plus before importing the model's own LIBERO helpers.
        liberoplus = adapter.factory(args.benchmark_manifest, args.liberoplus_root, args.model)
    elif args.benchmark_manifest is not None or args.liberoplus_root is not None:
        ap.error("--benchmark-manifest/--liberoplus-root apply to --benchmark liberoplus only")
    if (args.inference_delay == "none") != (args.latency_ms is None):
        ap.error("--inference-delay blocking|async and --latency-ms go together")
    remote = args.model == "remote"
    if remote:
        if not args.remote_uri:
            ap.error("--model remote requires --remote-uri")
        if args.quant != "fp16" or args.quant_artifact or args.keep_bf16 or args.cuda_graphs:
            ap.error("a remote model is compressed where it is served: describe it with --remote-label, "
                     "not --quant/--quant-artifact/--keep-bf16/--cuda-graphs")
        if args.protocol is None:
            ap.error("--model remote requires an explicit --protocol (e.g. unified.v3)")
    elif args.remote_uri:
        ap.error("--remote-uri applies to --model remote only")
    if args.fastwam_mode != "first_frame" and args.model != "fastwam":
        ap.error("--fastwam-mode applies only to --model fastwam")
    if args.cuda_graphs and args.model != "vla_adapter":
        ap.error("--cuda-graphs is implemented for --model vla_adapter only")
    if args.keep_bf16 is not None and args.quant == "fp16":
        ap.error("--keep-bf16 applies to quantized runs only")
    if args.quant == "rtn_mixed" and args.keep_bf16 is None:
        ap.error("--quant rtn_mixed requires --keep-bf16 (a layer_sensitivity.py selection)")
    if args.quant in ACTIVATION_METHODS and not args.quant_calibration:
        ap.error(f"--quant {args.quant} requires --quant-calibration")
    preset = presets[args.quant]
    needs_artifact = preset and METHODS[preset["method"]].artifact
    if needs_artifact and args.quant_artifact is None:
        ap.error(f"--quant {args.quant} requires --quant-artifact: the scale/residual "
                 f"search is produced by 1.2/1.3 and this entry refuses to run RTN "
                 f"under an {args.quant.upper()} label")
    if not needs_artifact and args.quant_artifact is not None:
        ap.error(f"--quant {args.quant} takes no artifact")


    # a remote model has no source here; the "model repo" recorded is this checkout
    repo = (Path(__file__).resolve().parents[3] if remote else
            args.repo_root or EMB_ROOT / {"openvla": "OpenVLA", "vla_adapter": "VLA-Adapter", "fastwam": "FastWAM"}[args.model])
    if not repo.is_dir():
        ap.error(f"model source directory does not exist: {repo}")
    if args.model == "fastwam":
        if args.quant in ("rtn-llm", "rtn-all"):
            ap.error("rtn-llm/rtn-all are Prismatic-scope presets; FastWAM uses "
                     "--quant rtn with its own video_dit/action_dit range")
        if args.dataset_stats is None or not args.dataset_stats.is_file():
            ap.error("FastWAM requires an existing --dataset-stats JSON")
    try:
        PolicyClass = None if remote else policy_class(args.model, repo)
    except ValueError as exc:
        ap.error(str(exc))
    from embodiq.core.protocol import PROTOCOLS
    from embodiq.core.recorder import EpisodeRecorder
    from embodiq.core.result import TaskResult
    from embodiq.core.rollout import run_episode
    from embodiq.core.timing import LatencyAccumulator

    record = args.record or ("all" if args.save_videos else "off")
    proto = dataclasses.replace(
        PROTOCOLS[args.protocol or f"official.{args.model}"], num_trials_per_task=args.trials,
        save_videos=args.save_videos, record=record,
    )
    if args.seed is not None:
        proto = dataclasses.replace(proto, seed_base=args.seed)
    if args.model in ("openvla", "fastwam") and args.checkpoint is None:
        ap.error(f"{args.model} requires --checkpoint")
    ckpt = args.remote_uri if remote else str(args.checkpoint or args.checkpoint_root / SUITE_TO_CKPT[args.suite])
    if not remote and not (Path(ckpt).is_file() if args.model == "fastwam" else Path(ckpt).is_dir()):
        ap.error(f"checkpoint directory does not exist: {ckpt}; set --checkpoint-root")

    quant_apply = None
    quant_meta = {"method": "fp16", "mode": "none", "scope": []}
    if preset is not None:
        from embodiq.quant.api import make_quant_apply
        from embodiq.quant.spec import HSASpec, QuantSpec

        # Main-matrix methods take the model's shared range; the rtn-llm/rtn-all
        # supplementary presets carry their own.
        scope = preset.get("scopes") or MODEL_SCOPES[args.model]
        hsa = HSASpec(rho=args.hsa_rho) if preset["method"] == "hsa" else None
        from embodiq.quant.spec import keep_selection
        keep, selection = keep_selection(args.keep_bf16) if args.keep_bf16 else ((), None)
        kernel = "auto" if args.kernel == "tinygemm" else args.kernel   # "auto" keeps the old spec hash
        spec = QuantSpec(method=preset["method"], hsa=hsa, keep_bf16=keep, kernel=kernel,
                         options=args.quant_options)
        calibration = None
        if args.quant_calibration:
            import torch
            from embodiq.pipeline import digest
            calibration = torch.load(args.quant_calibration, map_location="cpu", weights_only=True)
        quant_apply = make_quant_apply(spec, scopes=set(scope), calibration=calibration,
                                       artifact=args.quant_artifact, verbose=True)
        quant_meta = {"method": spec.method, "mode": "packed", "w_bits": spec.w_bit,
                      "group_size": spec.group_size, "scope": list(scope),
                      "kernel": spec.kernel_name, "spec_id": spec.id, "spec_hash": spec.spec_hash}
        if args.quant_calibration:
            quant_meta["calibration_sha256"] = digest(args.quant_calibration)
        if spec.options:
            quant_meta["options"] = spec.options
        if spec.w_bit == 8:
            quant_meta["group_size"] = None
        if spec.keep_bf16:
            quant_meta["keep_bf16"] = list(spec.keep_bf16)
            quant_meta["keep_selection"] = selection
            # the plain spec, for "same condition across suites" (each suite keeps other layers)
            quant_meta["base_spec_hash"] = dataclasses.replace(spec, keep_bf16=()).spec_hash
        if preset.get("mixed"):
            quant_meta["method"] = args.quant
        if hsa is not None:
            quant_meta["hsa"] = dataclasses.asdict(hsa)

    if args.deterministic:
        from embodiq.core import determinism
        determinism.enable()

    # Load the model ONCE for the whole suite.
    policy_kwargs = {}
    if args.model == "fastwam":
        policy_kwargs = dict(repo_root=repo, dataset_stats=args.dataset_stats,
                             compile_infer=args.compile_action_infer, seed=proto.seed_base,
                             action_infer_mode=args.fastwam_mode)
    if args.cuda_graphs:
        policy_kwargs["cuda_graphs"] = True
    if remote:
        from embodiq.remote.client import RemotePolicy
        policy = RemotePolicy(args.remote_uri, args.remote_format, replan_steps=args.remote_replan_steps,
                              model_id=args.remote_model_id)
        # EmbodiQ applies no compression to a served model: method fp16 here means "as served",
        # and the label says what the server runs (its own quantization, if any)
        quant_meta = {"method": "fp16", "mode": "server", "scope": [], "label": args.remote_label}
    else:
        policy = PolicyClass(ckpt, args.suite, device_index=0, quant_apply=quant_apply, **policy_kwargs)
    t_load = time.time()
    policy.load()
    policy.spec = dataclasses.replace(policy.spec, quant_id=args.remote_label if remote else args.quant)
    print(f"[{args.suite}/{args.quant}] model loaded in {time.time()-t_load:.1f}s", flush=True)
    from embodiq.core.rollout import InferenceDelay
    delay = InferenceDelay.from_ms(args.inference_delay, args.latency_ms or 0.0, args.control_hz)
    if args.inference_delay != "none":
        # a property of how the policy is deployed: recorded with the policy, part of its condition
        policy.spec = dataclasses.replace(policy.spec, extra={**policy.spec.extra, "inference_delay": {
            "mode": delay.mode, "steps": delay.steps, "ms": delay.ms, "control_hz": delay.control_hz}})
        print(f"[{args.suite}] inference delay: {delay.mode}, {delay.ms:g} ms = {delay.steps} control steps", flush=True)
    if getattr(policy, "quant_report", None) is not None:
        quant_meta.update(policy.quant_report.accounting())
        quant_meta.pop("layers", None)
        quant_meta["tensor_storage_bytes_before"] = policy.quant_report.tensor_storage_before
        quant_meta["tensor_storage_bytes_after"] = policy.quant_report.tensor_storage_after
        # Historical accounting covers Linear modules, not the whole model.
        quant_meta["compression_linear_modules_estimate"] = quant_meta.pop("compression_whole_model", None)
        quant_meta["tensor_storage_compression"] = policy.quant_report.tensor_storage_before / policy.quant_report.tensor_storage_after
        artifact_meta = getattr(policy.quant_report, "artifact", None)
        if artifact_meta is not None:
            quant_meta["artifact"] = artifact_meta
            quant_meta["implementation"] = artifact_meta["implementation"]
            quant_meta["implementation_version"] = artifact_meta["implementation_version"]
        report_dir = args.out / "quant_reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        # task shards of one rollout write this concurrently: same content, atomic replace
        target = report_dir / f"{args.suite}_{args.quant}.json"
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(policy.quant_report.to_dict(), indent=2))
        os.replace(tmp, target)
    # Validate source identity even with uncommitted local implementation work.
    import hashlib
    source_hash = hashlib.sha256()
    # Keyed on the path WITHIN the package, so the digest does not change when
    # the checkout moves. Recorded alongside the digest as source_hash_basis so
    # a value from a different basis is never silently compared against one of
    # these.
    for path in sorted(PKG_ROOT.rglob("*.py")):
        source_hash.update(str(path.relative_to(PKG_ROOT)).encode())
        source_hash.update(path.read_bytes())

    factory = liberoplus or env_factory(args.model)
    task_ids = ([int(t) for t in args.tasks.split(",") if t != ""]
                or (factory.task_ids(args.suite) if liberoplus is not None
                    else list(range(factory.n_tasks(args.suite)))))
    args.out.mkdir(parents=True, exist_ok=True)

    git = {"embodiq": _git_sha(EMB_ROOT / "embodiq"),
           "model_repo": _git_sha(repo), "embodiq_source_sha256": source_hash.hexdigest(),
           # Results written before 2026-10-03 keyed the digest on the path
           # relative to the parent of the checkout, so their value is not
           # comparable with this one. Stating the basis makes that checkable
           # instead of a silent mismatch.
           "embodiq_source_hash_basis": "paths relative to src/embodiq"}
    versions = _versions()
    from embodiq.core import determinism
    versions["determinism"] = determinism.state()
    # EGL (GPU) and OSMesa (CPU) rasterize differently in the last bits: results record which
    versions["renderer"] = {"gl": os.environ.get("MUJOCO_GL", ""),
                            "egl_vendor_files": os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", ""),
                            "egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID", "")}
    if liberoplus is not None:
        versions["liberoplus"] = {"commit": _git_sha(liberoplus.root), "manifest": liberoplus.manifest["name"],
                                  "manifest_sha256": liberoplus.manifest["sha256"]}
    if proto.name in ("unified.v2", "unified.v3"):
        if versions.get("mujoco") != "3.3.2" or versions.get("robosuite") != "1.4.1":
            policy.unload()
            raise RuntimeError("Unified baselines require mujoco=3.3.2 and robosuite=1.4.1")

    contention = _detect_contention(0)
    if contention.get("contended"):
        print(f"[{args.suite}] WARNING: GPU shared with {contention['n_other_procs']} "
              f"other process(es) using {contention['other_mem_gib']} GiB -- "
              f"resource measurements are not headline results; contended=true.",
              flush=True)

    recorder = EpisodeRecorder(args.out, proto.record) if proto.record != "off" else None
    suite_ok = suite_n = suite_errors = 0
    import contextlib
    import fcntl

    @contextlib.contextmanager
    def claim(task_id):
        """Yield True if this evaluator owns the task (lock held until the task is written)."""
        if not args.claim_tasks:
            yield True
            return
        path = args.out / args.suite / f".task{task_id}.claim"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True

    for task_id in task_ids:
        with claim(task_id) as owned:
            if not owned:
                print(f"[{args.suite}] task {task_id}: claimed by another evaluator, skipping", flush=True)
                continue
            result_file = args.out / args.suite / f"gpu{args.gpu}_task{task_id}_results.json"
            if result_file.exists():
                from embodiq.core.resume import validate_resume
                saved = json.loads(result_file.read_text())
                validate_resume(saved, spec=policy.spec, protocol=proto, quant=quant_meta,
                                git=git, versions=versions, suite=args.suite, task_id=task_id)
                suite_ok += saved["successes"]
                suite_n += saved["total_episodes"]
                print(f"[{args.suite}] task {task_id}: already done, skipping", flush=True)
                continue

            desc = factory.task_description(args.suite, task_id)
            states = factory.initial_states(args.suite, task_id, proto.num_trials_per_task)
            state_file_sha256 = hashlib.sha256(factory.initial_state_path(args.suite, task_id).read_bytes()).hexdigest()
            env, _ = factory.make(args.suite, task_id, resolution=proto.env_resolution,
                                  seed=proto.seed_base)

            tr = TaskResult(
                task_suite=args.suite, task_id=task_id, task_description=desc,
                spec=policy.spec, protocol_name=proto.name,
                protocol_fields={k: v for k, v in dataclasses.asdict(proto).items() if k != "name"},
                gpu_id=args.gpu, quant=quant_meta, env_versions=versions, git=git,
                contended=bool(contention.get("contended")),
            )
            tr.env_versions = {**versions, "gpu_contention": contention}
            acc = LatencyAccumulator()

            # An in-flight checkpoint turns a stop into the loss of one episode
            # instead of a whole task. It is only usable when the config, the code
            # and the per-episode initial states all still match; anything else and
            # the task restarts from zero rather than being partially trusted.
            start_episode = 0
            partial_path = tr.partial_path(args.out)
            if args.checkpoint_every and partial_path.is_file():
                from embodiq.core.resume import rebuild_accumulator, validate_partial
                from embodiq.core.types import EpisodeRecord

                import numpy as np_mod

                def state_digest(index: int) -> str:
                    return hashlib.sha256(
                        np_mod.ascontiguousarray(states[index]).tobytes()).hexdigest()

                saved_partial = json.loads(partial_path.read_text())
                start_episode, reason = validate_partial(
                    saved_partial, spec=policy.spec, protocol=proto, quant=quant_meta,
                    git=git, versions=versions, suite=args.suite, task_id=task_id,
                    initial_state_sha256=state_digest)
                if start_episode:
                    tr.episodes = [EpisodeRecord.from_dict(e)
                                   for e in saved_partial["episodes"]]
                    n_queries = rebuild_accumulator(saved_partial, acc)
                    tr.aux_resumed = {"resumed_from_episode": start_episode,
                                      "restored_queries": n_queries,
                                      "memory_covers": "post_resume_only"}
                    print(f"[{args.suite}] task {task_id}: resuming at episode "
                          f"{start_episode + 1}/{proto.num_trials_per_task} "
                          f"({n_queries} query timings restored)", flush=True)
                else:
                    print(f"[{args.suite}] task {task_id}: discarding checkpoint "
                          f"({reason}); restarting the task", flush=True)
                    partial_path.unlink(missing_ok=True)

            # Warmup is per-process, not per-task: only pay it on the first task.
            if suite_n == 0 and start_episode == 0:
                from embodiq.core.rollout import build_observation

                env.reset()
                o = build_observation(env.set_init_state(states[0]), 0, desc)
                warm = policy.warmup(o, n=5)
                acc.compile_overhead_s = sum(warm)
                acc.warmup_queries_excluded = len(warm)
                policy._probe.reset_peak()

            t0 = time.time()
            for ep in range(start_episode, proto.num_trials_per_task):
                rec = run_episode(env, policy, proto, suite=args.suite, task_id=task_id,
                                  episode_idx=ep, initial_state=states[ep],
                                  task_description=desc, dummy_action=factory.dummy_action(),
                                  accumulator=acc, recorder=recorder, delay=delay)
                tr.episodes.append(rec)
                import numpy as np
                if remote:
                    rec.aux["server_infer_ms"] = policy.episode_timing()
                state_array = np.ascontiguousarray(states[ep])
                rec.aux.update(initial_state_id=ep, initial_state_file_sha256=state_file_sha256,
                               initial_state_sha256=hashlib.sha256(state_array.tobytes()).hexdigest(),
                               initial_state_dtype=str(state_array.dtype))
                if liberoplus is not None:
                    rec.aux.update(factory.episode_aux(args.suite, task_id))
                print(f"[{args.suite}] task {task_id} episode {ep + 1}/{proto.num_trials_per_task} "
                      f"status={rec.status.value} successes={tr.n_success} errors={tr.n_error}", flush=True)
                # Checkpoint AFTER aux is filled in, so the saved episode carries the
                # initial-state hash a later resume validates against.
                if args.checkpoint_every and (ep + 1) % args.checkpoint_every == 0:
                    tr.latency = acc
                    tr.memory = policy.memory_footprint()
                    tr.duration = time.time() - t0
                    tr.write_partial(args.out)
            env.close()

            tr.latency = acc
            tr.memory = policy.memory_footprint()
            tr.duration = time.time() - t0
            tr.write(args.out)

            suite_ok += tr.n_success
            suite_n += tr.n_scored
            suite_errors += tr.n_error
            print(f"[{args.suite}] task {task_id}: {tr.n_success}/{tr.n_scored} "
                  f"({100*tr.n_success/max(1,tr.n_scored):.1f}%)  err={tr.n_error}  "
                  f"{tr.duration/60:.1f} min  | running {100*suite_ok/max(1,suite_n):.1f}%", flush=True)

    policy.unload()
    print(f"[{args.suite}/{args.quant}] SUITE DONE: {suite_ok}/{suite_n} = "
          f"{100*suite_ok/max(1,suite_n):.2f}%", flush=True)
    return 1 if suite_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
