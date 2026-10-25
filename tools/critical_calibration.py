"""Build an AWQ calibration set that mixes training-demo frames with critical states.

    python tools/critical_calibration.py --rollout <quantized evaluator out dir> --suite libero_goal \
        --parity 0 --out calib/critical_v1/even

Critical states come from the failure attribution (``<rollout>/rescue/<suite>/task*_ep*.json``):
for every episode with a point of no return, the quantized run's own states around
[t*, t*'] are re-created exactly from its trace (core.recorder.restore re-executes the
recorded start and actions) and saved as observations. The rest of the budget is filled
with the standard training-demo calibration frames, spread evenly over tasks, so the
set has the same size as the standard one and only its composition differs.

``--parity`` keeps only failures whose episode index has that parity. Critical states
come from evaluation episodes, so an artifact calibrated on one parity must be evaluated
on the other one only (cross-fitting); the manifest records which episodes it may not
be evaluated on.

The output follows the calib/observations_training_v1 layout that
tools/generate_awq_artifact.py reads: <out>/<suite>/task<k>/{manifest.json, *.npz}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from embodiq.core.recorder import restore, trace_actions  # noqa: E402

KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def critical_steps(row: dict, n_actions: int, per_episode: int) -> list[int]:
    """Steps spread over [t* - 8, t*' + 8]: just before, at and after the decisive error."""
    lo, hi = max(0, row["t_star"] - 8), min(n_actions, row["t_lost"] + 8)
    return sorted({int(round(x)) for x in np.linspace(lo, hi, per_episode)})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rollout", type=Path, required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    ap.add_argument("--per-episode", type=int, default=4)
    ap.add_argument("--total", type=int, default=320, help="same size as the standard calibration set")
    ap.add_argument("--demo-observations", type=Path, default=ROOT / "calib/observations_training_v1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists")

    from replay_episode import make_env

    rows = []
    for path in sorted((args.rollout / "rescue" / args.suite).glob("task*_ep*.json")):
        r = json.loads(path.read_text())
        if r["category"] == "critical_point" and r["episode_idx"] % 2 == args.parity:
            rows.append(r)
    per_task: dict[int, list] = {}
    for r in rows:
        per_task.setdefault(r["task_id"], []).append(r)

    out_suite = args.out / args.suite
    critical = {}
    for task, task_rows in sorted(per_task.items()):
        env, _ = make_env(args.suite, task, 256)
        try:
            for r in task_rows:
                trace_path = args.rollout / r["source"]["trace"]
                if sha(trace_path) != r["source"]["trace_sha256"]:
                    raise ValueError(f"{trace_path} changed since the attribution")
                with np.load(trace_path, allow_pickle=False) as z:
                    trace = {k: z[k] for k in z.files}
                for step in critical_steps(r, len(trace_actions(trace)), args.per_episode):
                    obs, exact = restore(env, trace, step)
                    if not exact:
                        raise ValueError(f"{trace_path}: trace has no recorded start")
                    folder = out_suite / f"task{task}"
                    folder.mkdir(parents=True, exist_ok=True)
                    name = f"critical_ep{r['episode_idx']:03d}_step{step:04d}.npz"
                    np.savez(folder / name, **{k: np.asarray(obs[k]) for k in KEYS})
                    critical.setdefault(task, []).append({
                        "file": name, "sha256": sha(folder / name), "split": "calibration",
                        "demo_id": f"critical_ep{r['episode_idx']}", "frame_id": step, "source": "critical_state",
                        "episode_idx": r["episode_idx"], "t_star": r["t_star"], "t_lost": r["t_lost"]})
        finally:
            env.close()

    n_critical = sum(len(v) for v in critical.values())
    budget = args.total - n_critical
    if budget < 0:
        ap.error(f"{n_critical} critical frames exceed --total {args.total}")
    tasks = sorted(int(p.name[4:]) for p in (args.demo_observations / args.suite).glob("task*"))
    share = {t: budget // len(tasks) + (1 if i < budget % len(tasks) else 0) for i, t in enumerate(tasks)}
    for task in tasks:
        src = args.demo_observations / args.suite / f"task{task}"
        manifest = json.loads((src / "manifest.json").read_text())
        demo = sorted((o for o in manifest["observations"] if o["split"] == "calibration"), key=lambda o: o["file"])
        if len(demo) < share[task]:
            ap.error(f"task {task}: {len(demo)} demo frames, need {share[task]}")
        # spread evenly over demos and frames instead of taking the first demos only
        keep = [demo[int(i)] for i in np.linspace(0, len(demo) - 1, share[task])] if share[task] else []
        folder = out_suite / f"task{task}"
        folder.mkdir(parents=True, exist_ok=True)
        for o in keep:
            shutil.copy2(src / o["file"], folder / o["file"])
        manifest["observations"] = [{**o, "source": "training_demo"} for o in keep] + critical.get(task, [])
        manifest["critical_calibration"] = {
            "rollout": str(args.rollout), "parity": args.parity, "per_episode": args.per_episode,
            "excluded_from_evaluation": f"episodes with index % 2 == {args.parity}"}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    summary = {"parity": args.parity, "critical_episodes": len(rows), "critical_frames": n_critical,
               "demo_frames": budget, "total": args.total,
               "critical_by_task": {t: len(v) for t, v in sorted(critical.items())}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
