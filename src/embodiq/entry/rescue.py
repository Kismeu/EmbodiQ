"""Differential rescue over a quantized run's recorded failures (see core.rescue).

    python -m embodiq.entry.rescue --rollout <quantized evaluator --out dir> \
        --suite libero_goal --model vla_adapter --repo-root ... --checkpoint ... \
        [--tasks 0,3] [--mode backward|scan --stride 4] [--record-branch]

Loads only the reference (FP16) policy: the quantized actions come from the
recorded traces. Writes ``<rollout>/rescue/<suite>/task<T>_ep<E>.json`` and
``<rollout>/rescue/summary_<suite>.json``. With ``--record-branch`` the
takeover at t* is recorded next to the parent episode
(``episodes/<suite>/task<T>/ep<E>_takeover<t*>``) and replays exactly on its own.
"""

from __future__ import annotations

from embodiq.backends.compat import tf_cpu_guard

tf_cpu_guard.apply()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from embodiq.core.protocol import RolloutProtocol  # noqa: E402
from embodiq.core.recorder import EpisodeRecorder, trace_actions  # noqa: E402
from embodiq.core.rescue import (RESCUE_SCHEMA, diagnose, query_boundaries, search,  # noqa: E402
                                 summarize, takeover, takeover_dict)
from embodiq.entry.run_adapter import CKPT_ROOT, SUITE_TO_CKPT, env_factory, policy_class  # noqa: E402


def protocol_from(saved: dict) -> RolloutProtocol:
    """The exact protocol the quantized episodes ran under, as their result records it."""
    return RolloutProtocol(**saved)


def failed_episodes(rollout: Path, suite: str, tasks: set[int] | None, episodes: set[int] | None):
    for path in sorted((rollout / suite).glob("*_results.json")):
        d = json.loads(path.read_text())
        if tasks is not None and d["task_id"] not in tasks:
            continue
        for ep in d["episodes"]:
            recording = (ep.get("aux") or {}).get("recording")
            # env_error is an invalid trial, not a policy failure
            if ep["status"] in ("success", "env_error") or not recording:
                continue
            if not (rollout / recording["trace"]).is_file():  # recording cleaned up in the workbench
                continue
            if episodes is not None and ep["episode_idx"] not in episodes:
                continue
            yield path, d, ep, recording


def already_done(rollout: Path, suite: str, row, record_branch: bool) -> bool:
    _path, d, ep, recording = row
    out = rollout / "rescue" / suite / f"task{d['task_id']}_ep{ep['episode_idx']}.json"
    try:
        done = json.loads(out.read_text())
    except (OSError, ValueError):
        return False
    if done.get("source", {}).get("trace_sha256") != recording["trace_sha256"]:
        return False
    if record_branch and ("reference" not in done or (done.get("t_star") is not None and "branch" not in done)):
        return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rollout", type=Path, required=True, help="quantized evaluator --out directory")
    ap.add_argument("--suite", required=True, choices=sorted(SUITE_TO_CKPT))
    ap.add_argument("--model", required=True, choices=("vla_adapter", "openvla", "fastwam"))
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--checkpoint-root", type=Path, default=CKPT_ROOT)
    ap.add_argument("--dataset-stats", type=Path)
    ap.add_argument("--fastwam-mode", default="first_frame", choices=("first_frame", "idm"))
    ap.add_argument("--tasks", default="", help="comma-separated task ids; default all")
    ap.add_argument("--episodes", default="", help="comma-separated episode ids; default all failed")
    ap.add_argument("--mode", default="backward", choices=("backward", "scan"))
    ap.add_argument("--stride", type=int, default=None,
                    help="boundaries between samples (default: 4 for backward, 1 for scan)")
    ap.add_argument("--record-branch", action="store_true",
                    help="record the reference policy's takeover at t* (video + exact trace)")
    ap.add_argument("--gpu", type=int, default=0, help="for the record only; select with CUDA_VISIBLE_DEVICES")
    ap.add_argument("--redo", action="store_true",
                    help="re-analyse episodes that already have a result for their current trace")
    args = ap.parse_args(argv)
    parse = lambda text: {int(x) for x in text.split(",") if x != ""} or None  # noqa: E731
    tasks, episodes = parse(args.tasks), parse(args.episodes)

    rows = list(failed_episodes(args.rollout, args.suite, tasks, episodes))
    if not args.redo:
        # An interrupted analysis resumes: keep results made from the current trace that
        # already have what this invocation would record.
        todo = [r for r in rows if not already_done(args.rollout, args.suite, r, args.record_branch)]
        if len(todo) < len(rows):
            print(f"[rescue] {len(rows) - len(todo)} of {len(rows)} already analysed; "
                  f"continuing with {len(todo)} (--redo to repeat)", flush=True)
        rows = todo
    if not rows:
        print(f"[rescue] no recorded failures under {args.rollout / args.suite}", flush=True)
        return 0
    first = rows[0][1]
    if first["policy"]["family"] != args.model:
        ap.error(f"rollout is {first['policy']['family']}, not {args.model}")
    if (first["policy"].get("extra") or {}).get("inference_delay"):
        ap.error("failure attribution of runs with inference time in the loop is not supported yet")
    proto = protocol_from(first["protocol"])
    if args.model in ("openvla", "fastwam") and args.checkpoint is None:
        ap.error(f"{args.model} requires --checkpoint")
    ckpt = str(args.checkpoint or args.checkpoint_root / SUITE_TO_CKPT[args.suite])

    PolicyClass = policy_class(args.model, args.repo_root)
    kwargs = {}
    if args.model == "fastwam":
        if args.dataset_stats is None:
            ap.error("FastWAM requires --dataset-stats")
        kwargs = dict(repo_root=args.repo_root, dataset_stats=args.dataset_stats, compile_infer=False,
                      seed=proto.seed_base, action_infer_mode=args.fastwam_mode)
    policy = PolicyClass(ckpt, args.suite, device_index=0, quant_apply=None, **kwargs)
    t_load = time.time()
    policy.load()
    print(f"[rescue] reference {args.model}/fp16 loaded in {time.time() - t_load:.1f}s; "
          f"{len(rows)} recorded failure(s)", flush=True)
    replan = proto.replan_steps or policy.spec.default_replan_steps
    max_steps = proto.steps_for(args.suite)
    factory = env_factory(args.model)
    out_dir = args.rollout / "rescue" / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)

    results, envs = [], {}
    try:
        for path, d, ep, recording in rows:
            task_id, ep_idx = d["task_id"], ep["episode_idx"]
            trace_path = args.rollout / recording["trace"]
            if hashlib.sha256(trace_path.read_bytes()).hexdigest() != recording["trace_sha256"]:
                raise ValueError(f"{trace_path} changed since it was recorded")
            with np.load(trace_path, allow_pickle=False) as z:
                trace = {k: z[k] for k in z.files}
            if task_id not in envs:
                for env in envs.values():
                    env.close()
                envs = {task_id: factory.make(args.suite, task_id, resolution=proto.env_resolution,
                                              seed=proto.seed_base)[0]}
            env = envs[task_id]
            desc = d["task_description"]
            common = dict(max_steps=max_steps, replan=replan, task_id=task_id, episode_idx=ep_idx,
                          task_description=desc, seed=ep["seed"], reseed_rngs=proto.reseed_each_episode)
            runs = {}

            def run(t):
                runs[t] = takeover(env, policy, trace, t, **common)
                print(f"[rescue] {args.suite} task {task_id} ep {ep_idx}: takeover at {t:3d} -> "
                      f"{runs[t].status} ({runs[t].env_steps} steps)", flush=True)
                return runs[t].success

            t_start = time.time()
            found = search(run, query_boundaries(trace), mode=args.mode, stride=args.stride)
            row = {"schema": RESCUE_SCHEMA, "suite": args.suite, "task_id": task_id, "episode_idx": ep_idx,
                   "task_description": desc, "episode_status": ep["status"], "episode_steps": ep["env_steps"],
                   "source": {"result": str(path.relative_to(args.rollout)), "trace": recording["trace"],
                              "trace_sha256": recording["trace_sha256"],
                              "quant": d["quant"].get("method"), "spec_hash": d["quant"].get("spec_hash")},
                   "reference": {"model": args.model, "quant": "fp16", "checkpoint": ckpt},
                   "protocol": d["protocol"], "max_steps": max_steps, **found,
                   "takeovers": [takeover_dict(runs[t]) for t in sorted(runs)],
                   "seconds": round(time.time() - t_start, 1)}
            t_star = found["t_star"]
            if t_star is not None:
                ref = runs[t_star]
                row["diagnosis"] = diagnose(trace, t_star, ref.first_chunk, ref.first_executed)
                if args.record_branch:
                    stem = Path(recording["trace"]).with_suffix("")
                    stem = stem.with_name(f"{stem.name}_takeover{t_star:04d}")
                    rec = EpisodeRecorder(args.rollout, "all")
                    branch = takeover(env, policy, trace, t_star, **common, recorder=rec, recorder_kwargs=dict(
                        suite=args.suite, task_id=task_id, episode_idx=ep_idx, stem=stem,
                        initial_state=trace["initial_state"], settle_steps=int(trace["settle_steps"]),
                        dummy_action=trace["settle_action"],
                        seed=int(trace["seed"]) if int(trace["seed"]) >= 0 else None,
                        prefix_actions=trace_actions(trace)[:t_star],
                        meta={"branch_of": recording["trace_sha256"], "branch_step": t_star}))
                    if branch.success != ref.success:
                        raise RuntimeError(f"takeover at {t_star} not reproducible: "
                                           f"{ref.status} then {branch.status}")
                    row["branch"] = branch.recording
            else:
                row["diagnosis"] = {}
            if args.record_branch and 0 in runs:
                # Takeover at step 0 is the reference policy's whole episode from the same start:
                # the side-by-side comparison, which "record failures" never keeps when FP16 succeeds.
                stem = Path(recording["trace"]).with_suffix("")
                stem = stem.with_name(f"{stem.name}_reference")
                rec = EpisodeRecorder(args.rollout, "all")
                reference = takeover(env, policy, trace, 0, **common, recorder=rec, recorder_kwargs=dict(
                    suite=args.suite, task_id=task_id, episode_idx=ep_idx, stem=stem,
                    initial_state=trace["initial_state"], settle_steps=int(trace["settle_steps"]),
                    dummy_action=trace["settle_action"],
                    seed=int(trace["seed"]) if int(trace["seed"]) >= 0 else None,
                    meta={"reference_of": recording["trace_sha256"], "branch_step": 0}))
                if reference.success != runs[0].success:
                    raise RuntimeError(f"reference run not reproducible: {runs[0].status} then {reference.status}")
                row["reference"] = reference.recording
            out = out_dir / f"task{task_id}_ep{ep_idx}.json"
            tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(row, indent=1, ensure_ascii=False))
            os.replace(tmp, out)
            results.append(row)
            print(f"[rescue] {args.suite} task {task_id} ep {ep_idx}: {found['category']}"
                  + (f", t*={t_star}, lost by {found['t_lost']} of {ep['env_steps']}"
                     + (f", transient {found['transient']}" if found['transient'] else "")
                     if t_star is not None else "")
                  + f" ({len(runs)} takeovers, {row['seconds']} s)", flush=True)
    finally:
        for env in envs.values():
            env.close()
        policy.unload()

    summary_path = args.rollout / "rescue" / f"summary_{args.suite}.json"
    rows_all = [json.loads(p.read_text()) for p in sorted(out_dir.glob("task*_ep*.json"))]
    summary_path.write_text(json.dumps(summarize(rows_all), indent=1, ensure_ascii=False))
    print(f"[rescue] wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
