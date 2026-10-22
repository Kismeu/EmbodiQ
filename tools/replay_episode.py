"""Replay a recorded episode in LIBERO from its trace, without the model.

    python tools/replay_episode.py <rollout_out>/episodes/libero_goal/task3/ep017.npz \
        --suite libero_goal --task 3 [--video replay.mp4] [--from-step 120]

A trace (core.recorder, embodiq/episode_trace/2) holds the episode's start --
LIBERO initial state, settle steps and action, env seed -- the executed
actions, and the MuJoCo state after settling and after every step. Replay
re-runs the start and the recorded actions, and checks every step against the
recorded state; on a real LIBERO episode this is bit-exact.

``--from-step t`` reaches step t the same way (the prefix is re-executed, not
skipped), so the state handed on at t is exact. That is the branching point for
running a different policy -- e.g. the FP16 reference -- from the moment a
quantized policy went wrong; ``restore`` exposes it to other tools.

Why not restore the recorded state at t directly: MuJoCo state does not include
the OSC controller's internal goal, so relative actions drift from there
(measured: max state deviation 5.2 over 400 steps). Traces recorded before /2
carry no start and can only be replayed that way; the result says
``"exact": false``.

Re-running the *model* is not a replay: bf16 and packed int4 kernels are not
bitwise deterministic, and 400 closed-loop steps amplify the difference.

Run with the LIBERO-capable interpreter of any model environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodiq.core.recorder import view_frame  # noqa: E402


def make_env(suite: str, task_id: int, resolution: int):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution,
                             camera_widths=resolution)
    return env, task.language


def restore(env, trace: dict, step: int = 0, *, seed: int = 0, on_step=None):
    """Bring ``env`` to the state after ``step`` recorded actions; returns (obs, exact).

    ``on_step(t, obs)`` is called after settling (t=0) and after each prefix action.
    """
    exact = "initial_state" in trace
    recorded_seed = int(trace["seed"]) if exact else -1
    env.seed(recorded_seed if recorded_seed >= 0 else seed)
    env.reset()
    if not exact:
        return env.set_init_state(trace["sim_states"][step]), False
    obs = env.set_init_state(trace["initial_state"])
    for _ in range(int(trace["settle_steps"])):
        obs, _r, _d, _i = env.step(trace["settle_action"].tolist())
    if on_step is not None:
        on_step(0, obs)
    for t in range(step):
        obs, _r, _d, _i = env.step(trace["actions"][t].tolist())
        if on_step is not None:
            on_step(t + 1, obs)
    return obs, True


def replay(trace_path: Path, suite: str, task_id: int, *, from_step: int = 0, resolution: int = 256,
           seed: int = 0, video: Path | None = None, fps: int = 20) -> dict:
    with np.load(trace_path, allow_pickle=False) as z:
        trace = {k: z[k] for k in z.files}
    if "sim_states" not in trace:
        raise ValueError(f"{trace_path} has no sim_states; it was recorded without state capture")
    actions, states = trace["actions"], trace["sim_states"]
    if not 0 <= from_step <= len(actions):
        raise ValueError(f"--from-step must be in [0, {len(actions)}]")
    env, language = make_env(suite, task_id, resolution)
    writer = None
    deviation = []

    def check(t, _obs):
        if t < len(states):
            deviation.append(float(np.abs(env.get_sim_state() - states[t]).max()))

    try:
        obs, exact = restore(env, trace, from_step, seed=seed, on_step=check)
        if video is not None:
            import imageio
            writer = imageio.get_writer(str(video), fps=fps, codec="libx264",
                                        pixelformat="yuv420p", macro_block_size=16)
            writer.append_data(view_frame(obs))
        done, t = False, from_step
        for t in range(from_step, len(actions)):
            obs, _r, done, _info = env.step(actions[t].tolist())
            check(t + 1, obs)
            if writer is not None:
                writer.append_data(view_frame(obs))
            if done:
                break
        return {
            "trace": str(trace_path), "suite": suite, "task_id": task_id, "task": language,
            "exact": exact, "from_step": from_step,
            "replayed_steps": len(actions[from_step:t + 1]) if len(actions) else 0,
            "recorded_steps": int(len(actions)), "success": bool(done),
            "max_state_deviation": max(deviation, default=0.0),
            "final_state_deviation": deviation[-1] if deviation else 0.0,
            "video": str(video) if video else None,
        }
    finally:
        if writer is not None:
            writer.close()
        env.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", type=Path, help="ep###.npz written by --record")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--from-step", type=int, default=0)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0, help="env seed for traces that do not record one")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--json", type=Path, help="also write the summary here")
    args = ap.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = replay(args.trace, args.suite, args.task, from_step=args.from_step,
                 resolution=args.resolution, seed=args.seed, video=args.video)
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
