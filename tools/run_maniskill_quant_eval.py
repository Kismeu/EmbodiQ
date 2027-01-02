"""OpenVLA-7B on ManiSkill3. Select a GPU with CUDA_VISIBLE_DEVICES.

    python tools/run_maniskill_quant_eval.py --quant fp16 --out runs/fp16
    python tools/run_maniskill_quant_eval.py --quant rtn --out runs/rtn
    python tools/run_maniskill_quant_eval.py --out runs --aggregate-report results/closed_loop_maniskill3.json
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodiq import quant_eval as shared
from embodiq.quant_eval import aggregate, quantize, task_complete

CHECKPOINT = "Juelg/openvla-7b-finetuned-maniskill"
UNNORM_KEY = "maniskill_human:7.0.0"
SUITE = "tabletop_4tasks"
INSTRUCTIONS = {
    "PickCube-v1": "pick up the cube",
    "PushCube-v1": "push the cube away from the robot base",
    "StackCube-v1": "stack the red cube on the green cube",
    "PullCube-v1": "pull the cube towards the robot base",
}
# The paired report format uses integer task IDs. Never renumber a GPU's subset.
TASKS = tuple(INSTRUCTIONS)


def as_numpy(value):
    import numpy as np

    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def camera_image(env, obs):
    from PIL import Image

    rendered = env.render() if hasattr(env, "render") else None
    if rendered is not None:
        rgb = as_numpy(rendered)
    else:
        sensors = obs["sensor_data"]
        sensor = sensors["base_camera"] if "base_camera" in sensors else next(iter(sensors.values()))
        rgb = as_numpy(sensor["rgb"])
    if rgb.ndim == 4:
        rgb = rgb[0]
    return Image.fromarray(rgb.astype("uint8")).convert("RGB")


def predict_action(vla, processor, image, instruction, device):
    import numpy as np
    import torch

    prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
    batch = processor(prompt, image)
    inputs = {k: v.to(device, dtype=torch.bfloat16) if k == "pixel_values" else v.to(device)
              for k, v in batch.items()}
    action = vla.predict_action(**inputs, unnorm_key=UNNORM_KEY, do_sample=False)
    action = np.array(as_numpy(action), dtype=np.float32, copy=True).reshape(7)
    if not np.isfinite(action).all():
        raise ValueError("Expected a finite 7D ManiSkill action")
    action[-1] = 2 * action[-1] - 1
    return action


def rollout(args, env, env_id, vla, processor, device, episode_idx, capture=None):
    from embodiq.core.rollout import reseed
    from embodiq.core.types import EpisodeRecord, EpisodeStatus

    seed = args.seed + episode_idx
    reseed(seed)
    obs, _ = env.reset(seed=seed)
    state = as_numpy(env.unwrapped.get_state())
    init_sha = hashlib.sha256(state.tobytes()).hexdigest()

    latencies = []
    env_time = 0.0
    action = None
    for step in range(args.max_steps):
        shared.check_stop(args.stop_file, step)
        start = perf_counter()
        image = camera_image(env, obs)
        if capture:
            capture(env, image, action)
            start = perf_counter()
        action = predict_action(vla, processor, image, INSTRUCTIONS[env_id], device)
        latencies.append(perf_counter() - start)
        start = perf_counter()
        obs, _, terminated, truncated, info = env.step(action)
        success = bool(info.get("success", False))
        env_time += perf_counter() - start
        if success or terminated or truncated:
            break
    if capture:
        capture(env, camera_image(env, obs), action)

    return EpisodeRecord(
        episode_idx=episode_idx, seed=seed, env_steps=step + 1, n_queries=len(latencies),
        status=EpisodeStatus.SUCCESS if success else EpisodeStatus.TIMEOUT,
        query_latency_s=latencies, env_step_s_total=env_time,
        aux={"initial_state_sha256": init_sha, "env_id": env_id},
    )


def load_policy(args):
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from embodiq.core.types import GripperConvention, PolicySpec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Each worker sees one GPU. Stream the shards directly there instead of
    # allocating two additional full 7B copies in the container's CPU budget.
    placement = {"low_cpu_mem_usage": True, "device_map": {"": 0}} if device == "cuda" else {}
    vla = AutoModelForVision2Seq.from_pretrained(
        args.checkpoint, trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True, **placement,
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    spec = PolicySpec(
        model_id=args.model, family=args.model, checkpoint=args.checkpoint, quant_id=args.quant,
        cameras=("human_camera",), env_resolution=256, uses_proprio=False, chunk_size=1,
        default_replan_steps=1, gripper=GripperConvention.ENV_NATIVE, torch_dtype="bfloat16",
    )
    return vla, spec, processor, device


def make_env(env_id):
    import gymnasium as gym
    import mani_skill.envs  # register the environments with Gymnasium

    return gym.make(
        env_id, obs_mode="rgb", control_mode="pd_ee_delta_pose", render_mode="rgb_array",
        human_render_camera_configs={"width": 256, "height": 256}, num_envs=1,
    )


def evaluate(args, tasks):
    import torch
    from embodiq.core.result import TaskResult

    vla, spec, processor, device = load_policy(args)
    calibrate_fn = None
    if args.quant in shared.CALIBRATED_METHODS and tasks:
        def calibrate_fn():
            from embodiq.core.rollout import reseed

            first_tid = args.calibration_task_id
            env_id = TASKS[first_tid]
            with closing(make_env(env_id)) as env:
                reseed(args.seed)
                obs, _ = env.reset(seed=args.seed)
                for step in range(min(args.max_steps, 12)):
                    shared.check_stop(args.stop_file, step)
                    img = camera_image(env, obs)
                    act = predict_action(vla, processor, img, INSTRUCTIONS[env_id], device)
                    obs, _, terminated, truncated, info = env.step(act)
                    if info.get("success") or terminated or truncated:
                        break

    options = shared.task_options(
        args, spec, vla, quantize(vla, args.quant, calibrate_fn=calibrate_fn), shared.EXCLUDED, "openvla.maniskill3",
        max_steps=args.max_steps, initial_state_source="env.reset", control_mode="pd_ee_delta_pose",
        unnorm_key=UNNORM_KEY,
    )
    for tid, checkpoint in tasks.items():
        shared.check_stop(args.stop_file)
        env_id = TASKS[tid]
        result = TaskResult(task_id=tid, task_description=INSTRUCTIONS[env_id], **options)
        with closing(make_env(env_id)) as env, torch.inference_mode():
            shared.run_episodes(args, result, checkpoint,
                                lambda i: rollout(args, env, env_id, vla, processor, device, i))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shared.add_arguments(parser, trials=10, checkpoint=CHECKPOINT)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.set_defaults(model="openvla-7b", suite=SUITE, benchmark="maniskill3", tasks=",".join(TASKS))
    args = parser.parse_args()
    if args.aggregate_report:
        return aggregate(args)
    tasks = [name.strip() for name in args.tasks.split(",")]
    if args.trials < 1 or args.max_steps < 1 or not set(tasks).issubset(TASKS):
        parser.error(f"Use positive --trials and --max-steps with tasks from {', '.join(TASKS)}")
    shared.run_pending(args, [TASKS.index(name) for name in tasks], evaluate)


if __name__ == "__main__":
    main()
