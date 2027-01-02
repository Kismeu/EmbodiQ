"""SmolVLA and π0.5 on RoboCasa365 PandaOmron. Select a GPU with CUDA_VISIBLE_DEVICES.

Both GPU shards write to the same method directory.
    --gpu-label 0 --tasks CloseFridge,OpenDrawer
    --gpu-label 1 --tasks OpenCabinet,CloseToasterOvenDoor

    python tools/run_robocasa_quant_eval.py --quant fp16 --out runs/fp16
    python tools/run_robocasa_quant_eval.py --quant rtn --out runs/rtn
    python tools/run_robocasa_quant_eval.py --out runs --aggregate-report results/closed_loop_smolvla_robocasa.json
"""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodiq import quant_eval as shared

CHECKPOINT = "/workspace/emb_env/checkpoints/smolvla-robocasa"
SUITE = "robocasa_single"
TASKS = ("CloseFridge", "OpenDrawer", "OpenCabinet", "CloseToasterOvenDoor")
ENV_OPTIONS = dict(split="target", obj_registries=("lightwheel",))
DEFAULT_CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
RESOLUTION = 256
EXCLUDED = (*shared.EXCLUDED, "action_out_proj")


def quantize(policy, method, calibrate_fn=None):
    return shared.quantize(policy, method, EXCLUDED, calibrate_fn=calibrate_fn)


def camera_keys(checkpoint, config):
    path = Path(checkpoint) / "train_config.json"
    training = json.loads(path.read_text()) if path.is_file() else {}
    rename = training.get("rename_map") or {}
    if not rename and "observation.images.camera1" in config.input_features:
        # SmolVLA numbers the right view before the wrist.
        return {cam: f"observation.images.camera{i}" for cam, i in zip(DEFAULT_CAMERAS, (1, 3, 2))}
    return {cam: rename.get(f"observation.images.{cam}", f"observation.images.{cam}") for cam in DEFAULT_CAMERAS}


def state_vector(obs, model="smolvla"):
    base = (obs.get("state.base_position", np.zeros(3)), obs.get("state.base_rotation", np.zeros(4)))
    arm = (obs.get("state.end_effector_position_relative", np.zeros(3)),
           obs.get("state.end_effector_rotation_relative", np.zeros(4)))
    pose = arm + base if model == "pi05" else base + arm
    return np.concatenate((*pose, obs.get("state.gripper_qpos", np.zeros(2))), axis=-1).astype(np.float32)


def action_dict(act, model="smolvla"):
    if act.shape != (12,) or not np.isfinite(act).all():
        raise ValueError("Expected a finite 12D RoboCasa action")
    # The gripper travels with the arm in actions, but is last in both state vectors.
    base, arm = (act[7:], act[:7]) if model == "pi05" else (act[:5], act[5:])
    return {
        "action.base_motion": base[:4],
        "action.control_mode": base[4:5],
        "action.end_effector_position": arm[:3],
        "action.end_effector_rotation": arm[3:6],
        "action.gripper_close": arm[6:7],
    }


def initial_state_sha256(env, state, seed):
    # EGL can vary by one RGB level across workers with identical physics.
    sim = getattr(env.env, "sim", None)
    physics = b""
    if hasattr(sim, "get_state"):
        physics = np.asarray(sim.get_state().flatten(), dtype=np.float64).tobytes()
    return hashlib.sha256(physics + state.tobytes() + str(seed).encode()).hexdigest()


def rollout(args, result, policy, select_action, horizon, episode_idx, capture=None):
    from robocasa.wrappers.gym_wrapper import RoboCasaGymEnv
    from embodiq.core.rollout import reseed
    from embodiq.core.types import EpisodeRecord, EpisodeStatus

    task_name = TASKS[result.task_id]
    seed = args.seed + episode_idx
    # RoboCasa samples the kitchen layout and style during construction.
    reseed(seed)
    env = RoboCasaGymEnv(env_name=task_name, camera_widths=RESOLUTION, camera_heights=RESOLUTION,
                         seed=seed, **ENV_OPTIONS)
    with closing(env):
        reseed(seed)
        obs, _ = env.reset(seed=seed)
        policy.reset()
        result.task_description = env.env.get_ep_meta().get("lang", task_name)
        if capture:
            capture(env, obs)

        latencies = []
        env_time = 0.0
        for step in range(horizon):
            shared.check_stop(args.stop_file, step)
            state = state_vector(obs, args.model)
            if step == 0:
                init_sha = initial_state_sha256(env, state, seed)
            start = perf_counter()
            action = action_dict(select_action(obs, state, result.task_description), args.model)
            if step % result.spec.default_replan_steps == 0:
                latencies.append(perf_counter() - start)

            start = perf_counter()
            obs, _, done, truncated, info = env.step(action)
            success = bool(info.get("success", False))
            env_time += perf_counter() - start
            if capture:
                capture(env, obs, action)
            if success or done or truncated:
                break

    return EpisodeRecord(
        episode_idx=episode_idx, seed=seed, env_steps=step + 1, n_queries=len(latencies),
        status=EpisodeStatus.SUCCESS if success else EpisodeStatus.TIMEOUT,
        query_latency_s=latencies, env_step_s_total=env_time,
        aux={"initial_state_sha256": init_sha, "env_id": task_name},
    )


def load_policy(args):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        os.environ.setdefault("MUJOCO_GL", "egl")
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from embodiq.core.types import GripperConvention, PolicySpec

    policy = shared.load_lerobot_policy(get_policy_class(args.model), args).to(device).eval()
    config = policy.config
    pre, post = make_pre_post_processors(
        config, pretrained_path=args.checkpoint, preprocessor_overrides={"device_processor": {"device": device}},
    )
    cameras = camera_keys(args.checkpoint, config)
    dtype = getattr(config, "dtype", None) or next(policy.parameters()).dtype
    chunk_size = getattr(config, "chunk_size", getattr(config, "n_action_steps", 1))
    spec = PolicySpec(
        model_id=args.model, family=args.model, checkpoint=args.checkpoint, quant_id=args.quant,
        cameras=DEFAULT_CAMERAS, env_resolution=RESOLUTION, uses_proprio=True,
        chunk_size=chunk_size, default_replan_steps=getattr(config, "n_action_steps", chunk_size),
        gripper=GripperConvention.ENV_NATIVE, torch_dtype=str(dtype).removeprefix("torch."),
    )
    use_amp = device == "cuda" and spec.torch_dtype == "bfloat16"

    def select_action(obs, state, instruction):
        raw = {"observation.state": torch.from_numpy(state), "task": instruction}
        for cam, key in cameras.items():
            image = torch.from_numpy(np.ascontiguousarray(obs[f"video.{cam}"]))
            raw[key] = image.permute(2, 0, 1).float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext():
            action = post(policy.select_action(pre(raw)))
        return action.squeeze(0).detach().float().cpu().numpy()

    return policy, spec, select_action, cameras


def task_horizon(args, task_name):
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    return args.max_steps if args.max_steps is not None else int(get_task_horizon(task_name))


def evaluate(args, tasks):
    import torch
    from embodiq.core.result import TaskResult

    policy, spec, select_action, cameras = load_policy(args)
    calibrate_fn = None
    if args.quant in shared.CALIBRATED_METHODS and tasks:
        def calibrate_fn():
            from robocasa.wrappers.gym_wrapper import RoboCasaGymEnv
            from embodiq.core.rollout import reseed

            first_tid = args.calibration_task_id
            task_name = TASKS[first_tid]
            reseed(args.seed)
            env = RoboCasaGymEnv(env_name=task_name, camera_widths=RESOLUTION, camera_heights=RESOLUTION,
                                 seed=args.seed, **ENV_OPTIONS)
            with closing(env):
                reseed(args.seed)
                obs, _ = env.reset(seed=args.seed)
                policy.reset()
                lang = env.env.get_ep_meta().get("lang", task_name)
                warmup_steps = min(task_horizon(args, task_name), max(12, 6 * spec.default_replan_steps))
                for step in range(warmup_steps):
                    shared.check_stop(args.stop_file, step)
                    st = state_vector(obs, args.model)
                    act = action_dict(select_action(obs, st, lang), args.model)
                    obs, _, done, truncated, info = env.step(act)
                    if done or truncated or info.get("success"):
                        break

    options = shared.task_options(
        args, spec, policy, quantize(policy, args.quant, calibrate_fn=calibrate_fn), EXCLUDED, "lerobot.robocasa",
        max_steps=args.max_steps, initial_state_source="env.reset", camera_keys=cameras, **ENV_OPTIONS,
    )
    for tid, checkpoint in tasks.items():
        shared.check_stop(args.stop_file)
        task_name = TASKS[tid]
        horizon = task_horizon(args, task_name)
        result = TaskResult(task_id=tid, task_description=task_name, **options)
        with torch.inference_mode():
            shared.run_episodes(args, result, checkpoint,
                                lambda i: rollout(args, result, policy, select_action, horizon, i))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shared.add_arguments(parser, trials=6, checkpoint=CHECKPOINT)
    parser.add_argument("--model", choices=("smolvla", "pi05"), default="smolvla")
    parser.add_argument("--suite", choices=(SUITE,), default=SUITE)
    parser.add_argument("--benchmark", choices=("robocasa",), default="robocasa")
    parser.add_argument("--max-steps", type=int, help="Override the native horizon for every selected task")
    parser.set_defaults(tasks=",".join(TASKS))
    args = parser.parse_args()
    if args.aggregate_report:
        return shared.aggregate(args)
    tasks = [name.strip() for name in args.tasks.split(",")]
    if args.trials < 1 or (args.max_steps is not None and args.max_steps < 1) or not set(tasks).issubset(TASKS):
        parser.error(f"Use positive --trials and --max-steps with tasks from {', '.join(TASKS)}")
    shared.run_pending(args, [TASKS.index(name) for name in tasks], evaluate)


if __name__ == "__main__":
    main()
