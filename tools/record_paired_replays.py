"""Backfill small paired camera recordings without modifying the scored episodes.

    python tools/record_paired_replays.py --report closed_loop_pi05_robocasa_n24_v1 --gpu 0
    python tools/record_paired_replays.py --backfill --max-episodes 2
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resumable_batch as batch
from embodiq import quant_eval as shared
from embodiq.core.leaderboard import build_leaderboard, build_report
from embodiq.core.replays import FEATURED_REPORT, REPORT_ID, SCHEMA, replay_manifest
from embodiq.pipeline import ROOT, read
from embodiq.quant_eval import _atomic

PREFERENCE = ("rtn", "rtn_uniform", "nf4", "quarot", "hqq", "fp8")
VENVS = {"RoboCasa": "robocasa_venv", "SIMPLER": "simpler_venv", "ManiSkill3": "maniskill_venv"}
LIBERO_VENVS = {
    **dict.fromkeys(("pi0", "pi05", "pi0_fast"), "pi_venv"),
    **dict.fromkeys(("smolvla", "xvla"), "lerobot_venv"),
    "molmoact2": "molmo_venv",
    "openvla": "openvla_venv", "vla_adapter": "vla_adapter_venv", "openvla_oft": "openvla_oft_venv",
}
BENCHMARKS = {"RoboCasa": "robocasa", "SIMPLER": "simpler", "ManiSkill3": "maniskill3", "LIBERO-Plus": "liberoplus"}


def select_showcase_episodes(report, max_episodes=2, quant="auto"):
    """Return (baseline id, quantized id, samples), favoring short regressions on different tasks."""
    outcomes = report["method_outcomes"]
    fp = next((e["method_id"] for e in report.get("entries", []) if e.get("is_baseline")), "fp16")
    baseline = outcomes.get(fp, {})
    methods = [m for m in outcomes if m != fp]
    if quant == "auto":
        quant = next((m for m in PREFERENCE if m in methods and any(
            baseline.get(sid, {}).get("ok") and not ep["ok"] for sid, ep in outcomes[m].items()
        )), "rtn" if "rtn" in methods else next(iter(methods), None))
    if quant not in methods:
        return fp, quant, []

    other = outcomes[quant]
    candidates = []
    for ep in report["episodes_manifest"]:
        sid = ep["sample_id"]
        if sid not in baseline or sid not in other:
            continue
        a, b = baseline[sid], other[sid]
        if not (a["ok"] or b["ok"]):
            continue
        group = ep.get("row_key") or ep.get("category") or ep["task_id"]
        candidates.append((int(b["ok"]), group, a.get("steps") or float("inf"), ep))
    samples, seen = [], set()
    while candidates and len(samples) < max_episodes:
        best = min(candidates, key=lambda c: (c[0], c[1] in seen, c[2]))
        candidates.remove(best)
        seen.add(best[1])
        samples.append(best[3])
    return fp, quant, samples


def target_python(benchmark, family):
    venv = LIBERO_VENVS.get(family) if benchmark.startswith("LIBERO") else VENVS.get(benchmark)
    if not venv:
        return None
    for parent in (batch.SHM, batch.ENV_ROOT, batch.ENV_ROOT / "venvs"):
        python = parent / venv / "bin/python"
        if python.is_file():
            return python
    if (batch.ENV_ROOT / "venv_snapshots" / f"{venv}.tar.gz").is_file():
        return batch.SHM / venv / "bin/python"
    # The original Prismatic evaluations share a Python install, with a
    # separate source checkout selected inside each fresh worker.
    if family in ("openvla", "openvla_oft", "vla_adapter") and benchmark.startswith("LIBERO"):
        python = Path("/opt/embodiq_eval_venv/bin/python")
        if python.is_file():
            return python
    return None


def _runner_args(report, path, fp):
    raw = report["raw"]
    entry = report["entries"][0]
    # Older reports keep the checkpoint and horizon only in their per-task files.
    task = next((path.with_suffix("") / fp).glob("*/gpu*_task*_results.json"), None)
    saved = read(task) if task else {}
    protocol = raw.get("protocol")
    if not isinstance(protocol, dict):
        protocol = saved.get("protocol", {})
    benchmark = BENCHMARKS.get(entry["benchmark"], "libero")
    defaults = {"simpler": 80, "maniskill3": 100}
    # "openvla" alone selects the LIBERO camera contract in PolicySpec.
    model = "openvla-7b" if benchmark == "maniskill3" else entry["model_family"]
    return SimpleNamespace(
        model=model, benchmark=benchmark, suite=entry["task_set"], quant="fp16",
        checkpoint=raw.get("checkpoint") or saved.get("policy", {}).get("checkpoint"),
        seed=raw.get("seed", protocol.get("seed_base", 42)),
        trials=raw.get("trials_per_task", protocol.get("num_trials_per_task", 1)),
        max_steps=protocol.get("max_steps", defaults.get(benchmark)), protocol=protocol, stop_file=None,
    )


def _native_libero(args):
    """Original Prismatic reports use the packed quantizer and their full saved protocol."""
    import numpy as np
    from embodiq.entry.run_adapter import MODEL_SCOPES, env_factory, policy_class
    from embodiq.core.protocol import RolloutProtocol
    from embodiq.core.rollout import run_episode
    from embodiq.quant.api import make_quant_apply
    from embodiq.quant.spec import QuantSpec

    repo = batch.ENV_ROOT / ("OpenVLA" if args.model == "openvla" else "VLA-Adapter")
    if args.model == "openvla" and not repo.is_dir():
        repo = batch.ENV_ROOT / "openvla"
    protocol = RolloutProtocol(**args.protocol)
    factory = env_factory(args.model)
    if args.benchmark == "liberoplus":
        from embodiq.benchmarks.liberoplus import LiberoPlusEnvFactory
        factory = LiberoPlusEnvFactory(factory, args.manifest, args.liberoplus_root)
    policy = policy_class(args.model, repo)(args.checkpoint, args.suite)
    policy.load()

    def quantize(method):
        apply = make_quant_apply(QuantSpec(method=method), scopes=MODEL_SCOPES[args.model])
        return apply(policy.quantization_roots(), args.model)

    def play(ep, capture):
        tid, i = ep["task_id"], ep["episode_idx"]
        state = factory.initial_states(args.suite, tid, args.trials)[i]
        env, desc = factory.make(args.suite, tid, resolution=protocol.env_resolution, seed=args.seed)
        # Adapt the native EpisodeRecorder callbacks to the same post-step capture.
        recorder = SimpleNamespace(enabled=True, action=None, begin=lambda *a, **kw: None,
                                   on_query=lambda *a: None, abort=lambda: None, finish=lambda rec: None)
        recorder.on_action = lambda action: setattr(recorder, "action", action)
        recorder.observe = lambda obs, proprio: capture(env, obs, recorder.action)
        with closing(env):
            rec = run_episode(env, policy, protocol, suite=args.suite, task_id=tid, episode_idx=i,
                              initial_state=state, task_description=desc, dummy_action=factory.dummy_action(),
                              recorder=recorder)
        rec.aux["initial_state_sha256"] = hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()
        return rec

    return policy, policy.spec, play, quantize


def load_runner(args):
    """Load once, leaving the exact policy used by the rollout available for an in-place swap."""
    if args.benchmark == "liberoplus":
        from embodiq.benchmarks import liberoplus
        args.liberoplus_root = batch.SHM / "LIBERO-plus"
        args.manifest = liberoplus.load_manifest(ROOT / batch.MANIFEST)
        if args.protocol.get("manifest_sha256", args.manifest["sha256"]) != args.manifest["sha256"]:
            raise ValueError("LIBERO-Plus manifest changed since evaluation")
        liberoplus.activate(args.liberoplus_root)

    if args.benchmark == "robocasa":
        import run_robocasa_quant_eval as runner
        policy, spec, select, _ = runner.load_policy(args)

        def play(ep, capture):
            result = SimpleNamespace(task_id=ep["task_id"], spec=spec)
            horizon = runner.task_horizon(args, runner.TASKS[result.task_id])
            rec = runner.rollout(args, result, policy, select, horizon, ep["episode_idx"], capture)
            capture.instruction = result.task_description
            return rec

    elif args.benchmark == "simpler":
        import run_simpler_quant_eval as runner
        policy, spec, processor, device = runner.load_policy(args)
        import simpler_env

        def play(ep, capture):
            result = SimpleNamespace(task_id=ep["task_id"], spec=spec)
            with closing(simpler_env.make(runner.TASKS[result.task_id])) as env:
                rec = runner.rollout(args, env, result, policy, processor, device, ep["episode_idx"], capture)
                capture.instruction = result.task_description
                return rec

    elif args.benchmark == "maniskill3":
        import run_maniskill_quant_eval as runner
        policy, spec, processor, device = runner.load_policy(args)

        def play(ep, capture):
            name = runner.TASKS[ep["task_id"]]
            with closing(runner.make_env(name)) as env:
                return runner.rollout(args, env, name, policy, processor, device, ep["episode_idx"], capture)

    elif args.model in ("openvla", "vla_adapter"):
        return _native_libero(args)
    else:
        import run_lerobot_quant_eval as runner
        if args.model == "openvla_oft":
            import run_openvla_oft_quant_eval as oft
            policy, spec, select = oft.load_policy(args)
        else:
            policy, spec, select = runner.load_policy(args)
        load = runner.task_loader(args)

        def play(ep, capture):
            env, desc, states, _ = load(ep["task_id"])
            with closing(env):
                result = SimpleNamespace(spec=spec, task_suite=args.suite, task_description=desc,
                                         protocol_fields={"seed_base": args.seed})
                i = ep["episode_idx"]
                return runner.rollout(env, policy, select, result, i, states[i % len(states)], capture=capture)

        if args.model == "openvla_oft":
            return policy, spec, play, lambda method: oft.quantize(policy.model, method)
    return policy, spec, play, lambda method: runner.quantize(policy, method)


def record_pairs(report, args, quant, samples, directory):
    """Stage both arms before publishing. Failed reruns leave existing recordings intact."""
    import torch
    from embodiq.core.replay_capture import CAPTIONS, RolloutCapture
    from embodiq.core.types import EpisodeStatus

    rid = report["report_id"]
    entry = report["entries"][0]
    caption = CAPTIONS[args.benchmark]
    method = "rtn" if quant == "rtn_uniform" else quant
    manifest = dict(schema=SCHEMA, report_id=rid, model=entry["model"], benchmark=entry["benchmark"],
                    default_sample=samples[0]["sample_id"], quant_method=quant, cameras_caption=caption, episodes=[])
    docs = []
    for ep in samples:
        stem = f'task{ep["task_id"]}_ep{ep["episode_idx"]:03d}'
        doc = {k: ep[k] for k in ("suite", "sample_id", "task_id", "episode_idx", "task_description")}
        doc.update(schema="embodiq/replay3d/1", report_id=rid, scene_json=None,
                   cameras_caption=caption, methods={}, init_sha=ep.get("init_sha"))
        docs.append((stem, doc))
    if directory.is_symlink() or directory.parent.is_symlink() or (directory / "videos").is_symlink():
        raise ValueError("Replay output cannot be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        policy, spec, play, quantize = load_runner(args)
        try:
            for mid in ("fp16", quant):
                if mid != "fp16":
                    torch.cuda.empty_cache()
                    if not quantize(method):
                        raise ValueError("No eligible linear layers to quantize")
                label = shared.STANDARD_METHODS["fp16" if mid == "fp16" else method]["label"]
                for stem, doc in docs:
                    filename = f"{stem}_{mid}.mp4"
                    print(f'[record] {rid} {mid} {doc["sample_id"]}', flush=True)
                    with RolloutCapture(stage / filename, args.benchmark, spec.default_replan_steps) as capture:
                        with torch.inference_mode():
                            record = play(doc, capture)
                        if record.status not in (EpisodeStatus.SUCCESS, EpisodeStatus.TIMEOUT):
                            raise RuntimeError(f"Rollout failed: {record.error}")
                        initial = record.aux["initial_state_sha256"]
                        if doc["init_sha"] and initial != doc["init_sha"]:
                            raise ValueError(f'Initial state mismatch for {doc["sample_id"]}')
                        doc["init_sha"] = initial
                        if capture.instruction:
                            if mid != "fp16" and capture.instruction != doc["task_description"]:
                                raise ValueError(f'Instruction mismatch for {doc["sample_id"]}')
                            doc["task_description"] = capture.instruction
                        track = capture.telemetry(record)
                    doc["methods"][mid] = dict(track, label=label, video=f"/replays/{rid}/videos/{filename}")
        finally:
            if hasattr(policy, "unload"):
                policy.unload()

        for stem, doc in docs:
            fp, q = doc["methods"]["fp16"], doc["methods"][quant]
            item = {k: doc[k] for k in ("sample_id", "task_id", "episode_idx", "task_description")}
            manifest["episodes"].append(dict(item, file=stem + ".json", scene=None, quant_method=quant,
                                             fp16_steps=fp["total_steps"], quant_steps=q["total_steps"],
                                             fp16_video=fp["video"], quant_video=q["video"]))
            _atomic(stage / (stem + ".json"), doc)
        (directory / "videos").mkdir(exist_ok=True)
        for path in stage.glob("*.mp4"):
            os.replace(path, directory / "videos" / path.name)
        for path in stage.glob("*.json"):
            os.replace(path, directory / path.name)
        _atomic(directory / "manifest.json", manifest)
    return manifest


def process_report(options, path):
    rid = path.stem
    directory = options.results_dir / "replays" / rid

    def skip(reason):
        print(f"[skip] {rid}: {reason}", flush=True)

    if not REPORT_ID.fullmatch(rid) or rid == FEATURED_REPORT:
        return skip("invalid ID or bundled 3D report")
    if not options.force and replay_manifest(options.results_dir, rid):
        return skip("already recorded")
    report = build_report(rid, path.parent)
    if not report or not report["entries"] or report["raw"].get("status") not in (None, "completed", "measured"):
        return skip("no completed report")
    fp, quant, samples = select_showcase_episodes(report, options.max_episodes, options.quant)
    if not samples or quant not in PREFERENCE:
        return skip("no supported paired episodes")
    entry = report["entries"][0]
    if not options._worker:
        python = target_python(entry["benchmark"], entry["model_family"])
        if python is None:
            return skip(f'no interpreter or snapshot for {entry["model"]} · {entry["benchmark"]}')
        job = dict(python=str(python), extra_args=["liberoplus"] if entry["benchmark"] == "LIBERO-Plus" else [])
        batch.recover(job)
        env = batch.worker_env(job)
        if options.gpu is not None:
            env.update(CUDA_VISIBLE_DEVICES=str(options.gpu), MUJOCO_EGL_DEVICE_ID=str(options.gpu))
        # Backfills isolate incompatible LIBERO checkouts even if their Pythons share a binary.
        current = Path(sys.executable)
        if options.backfill or python.resolve() != current.resolve() or python.parent != current.parent:
            cmd = [str(python), str(Path(__file__).resolve()), "--_worker", "--results-dir", str(options.results_dir),
                   "--report", str(path), "--quant", quant, "--max-episodes", str(options.max_episodes)]
            if options.force:
                cmd.append("--force")
            if env.pop("EMBODIQ_SUPERVISED_REPLAY", None) == "1":
                # Keep the original PID and worker lease across the switch.
                # A stop-file pause can then terminate the actual GPU worker.
                os.execve(cmd[0], cmd, env)
            subprocess.run(cmd, env=env, cwd=ROOT, check=True)
            return
        os.environ.update(env)
    args = _runner_args(report, path, fp)
    if not args.checkpoint or (Path(args.checkpoint).is_absolute() and not Path(args.checkpoint).exists()):
        return skip("checkpoint unavailable")
    if args.benchmark == "liberoplus" and not (batch.SHM / "LIBERO-plus").is_dir():
        return skip("LIBERO-plus checkout unavailable")
    digest = shared.checkpoint_digest
    if args.model == "openvla_oft":
        from run_openvla_oft_quant_eval import checkpoint_digest as digest
    expected = report["raw"].get("checkpoint_sha256")
    if expected and digest(args.checkpoint) != expected:
        raise ValueError(f"{rid}: checkpoint changed since evaluation")
    record_pairs(report, args, quant, samples, directory)
    print(f"[saved] {directory / 'manifest.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", help="Report JSON path or report ID")
    mode.add_argument("--backfill", action="store_true")
    parser.add_argument("--reports", help="Comma-separated report IDs for --backfill")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-episodes", type=int, default=2)
    parser.add_argument("--quant", default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.results_dir = args.results_dir.resolve()
    if args.max_episodes < 1 or (args.reports and not args.backfill):
        parser.error("Use positive --max-episodes and supply --reports only with --backfill")
    if args.report:
        path = Path(args.report)
        if path.suffix != ".json":
            path = args.results_dir / f"{args.report}.json"
        elif not path.is_file():
            path = args.results_dir / path
        process_report(args, path.absolute())
        return 0

    wanted = {v.strip() for v in args.reports.split(",")} if args.reports else None
    failed = False
    for report in build_leaderboard(args.results_dir)["reports"]:
        rid = report["report_id"]
        if not report["is_primary"] or not rid.startswith("closed_loop_") or rid == FEATURED_REPORT:
            continue
        if wanted is not None and rid not in wanted:
            continue
        try:
            process_report(args, args.results_dir / report["file"])
        except Exception as exc:
            print(f"[warn] {rid}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
