"""SpatialVLA-4B on SIMPLER WidowX Bridge. Select a GPU with CUDA_VISIBLE_DEVICES.

Both GPU shards write to the same method directory.
    --gpu-label 0 --tasks widowx_spoon_on_towel,widowx_carrot_on_plate
    --gpu-label 1 --tasks widowx_stack_cube,widowx_put_eggplant_in_basket

    python tools/run_simpler_quant_eval.py --quant fp16 --out runs/fp16
    python tools/run_simpler_quant_eval.py --quant rtn --out runs/rtn
    python tools/run_simpler_quant_eval.py --out runs --aggregate-report results/closed_loop_spatialvla_simpler.json
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodiq import quant_eval as shared

CHECKPOINT = "/workspace/emb_env/checkpoints/spatialvla-4b-bridge"
UNNORM_KEY = "bridge_orig/1.0.0"
SUITE = "simpler_widowx"
TASKS = ("widowx_spoon_on_towel", "widowx_carrot_on_plate", "widowx_stack_cube", "widowx_put_eggplant_in_basket")
EXCLUDED = (*shared.EXCLUDED, "spatial_embed")
RESOLUTION = 224
ENSEMBLE_TEMP = -0.8


def quantize(vla, method, calibrate_fn=None):
    return shared.quantize(vla, method, EXCLUDED, calibrate_fn=calibrate_fn)


def camera_image(rgb):
    from PIL import Image

    size = (RESOLUTION, RESOLUTION)
    try:
        import cv2
    except ImportError:
        return Image.fromarray(rgb).resize(size, Image.Resampling.BOX)
    return Image.fromarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))


def rotation_vector(rpy):
    """Static XYZ Euler angles to axis times angle via the unit quaternion."""
    cr, cp, cy = np.cos(rpy / 2)
    sr, sp, sy = np.sin(rpy / 2)
    w = cr * cp * cy + sr * sp * sy
    xyz = np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])
    norm = np.linalg.norm(xyz)
    if norm < 3 * np.finfo(float).eps:
        return np.zeros(3)
    return xyz * (2 * np.arctan2(norm, w) / norm)


def predict_action(vla, processor, images, instruction, device, history):
    import torch

    inputs = processor(images=images, text=instruction, unnorm_key=UNNORM_KEY,
                       return_tensors="pt", do_normalize=False)
    # SpatialVLA calls .to() on the BatchFeature inside predict_action.
    for key, value in inputs.items():
        if torch.is_tensor(value):
            inputs[key] = value.to(device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
    outputs = vla.predict_action(inputs)
    raw_actions = processor.decode_actions(generation_outputs=outputs, unnorm_key=UNNORM_KEY)["actions"]
    history.append(raw_actions)
    # Align each chunk's prediction for this step, newest first.
    aligned = [chunk[age] for age, chunk in enumerate(reversed(history))]
    action = np.average(aligned, axis=0, weights=np.exp(ENSEMBLE_TEMP * np.arange(len(history))))
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite 7D WidowX action")
    gripper = 2.0 * (action[6:] > 0.5) - 1.0
    return np.concatenate([action[:3], rotation_vector(action[3:6]), gripper]).astype(np.float64)


def rollout(args, env, result, vla, processor, device, episode_idx, capture=None):
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from embodiq.core.rollout import reseed
    from embodiq.core.types import EpisodeRecord, EpisodeStatus

    seed = args.seed + episode_idx
    reseed(seed)
    obs, _ = env.reset(seed=seed, options={"reconfigure": True})
    if capture:
        capture(env, obs)
    obs_interval = getattr(processor, "obs_delta", 1)
    obs_horizon = (getattr(processor, "num_obs_steps", 1) - 1) * obs_interval + 1
    frames = deque(maxlen=obs_horizon)
    actions = deque(maxlen=result.spec.chunk_size)

    latencies = []
    env_time = 0.0
    for step in range(args.max_steps):
        shared.check_stop(args.stop_file, step)
        rgb = get_image_from_maniskill2_obs_dict(env, obs)
        instruction = env.get_language_instruction()
        if step == 0:
            result.task_description = instruction
            init_sha = hashlib.sha256(rgb.tobytes() + str(seed).encode()).hexdigest()
        start = perf_counter()
        image = camera_image(rgb)
        if not frames:
            frames.extend([image] * (obs_horizon - 1))
        frames.append(image)
        action = predict_action(vla, processor, list(frames)[::obs_interval], instruction, device, actions)
        latencies.append(perf_counter() - start)
        start = perf_counter()
        obs, _, success, truncated, _ = env.step(action)
        env_time += perf_counter() - start
        if capture:
            capture(env, obs, action)
        if success or truncated:
            break

    return EpisodeRecord(
        episode_idx=episode_idx, seed=seed, env_steps=step + 1, n_queries=len(latencies),
        status=EpisodeStatus.SUCCESS if success else EpisodeStatus.TIMEOUT,
        query_latency_s=latencies, env_step_s_total=env_time,
        aux={"initial_state_sha256": init_sha, "env_id": TASKS[result.task_id]},
    )


def load_policy(args):
    import ctypes
    import os

    os.environ.setdefault("MS2_REAL2SIM_ASSET_DIR", "/workspace/emb_env/ms2_real2sim_data")
    os.environ.setdefault("DISPLAY", "")
    libvulkan = Path(sys.executable).resolve().parents[1] / "lib/libvulkan.so.1"
    if libvulkan.is_file():
        ctypes.CDLL(str(libvulkan), mode=ctypes.RTLD_GLOBAL)
    import torch
    from transformers import AutoModel, AutoProcessor
    from embodiq.core.types import GripperConvention, PolicySpec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    placement = {"low_cpu_mem_usage": True, "device_map": {"": 0}} if device == "cuda" else {}
    vla = AutoModel.from_pretrained(
        args.checkpoint, trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True, **placement,
    ).to(device).eval()
    spec = PolicySpec(
        model_id=args.model, family=args.model, checkpoint=args.checkpoint, quant_id=args.quant,
        cameras=("3rd_view_camera",), env_resolution=RESOLUTION, uses_proprio=False,
        chunk_size=getattr(processor, "action_chunk_size", 1), default_replan_steps=1,
        gripper=GripperConvention.ENV_NATIVE_BINARIZED, torch_dtype="bfloat16",
    )
    return vla, spec, processor, device


def evaluate(args, tasks):
    import torch
    from embodiq.core.result import TaskResult

    vla, spec, processor, device = load_policy(args)
    import simpler_env

    calibrate_fn = None
    if args.quant in shared.CALIBRATED_METHODS and tasks:
        def calibrate_fn():
            from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
            from embodiq.core.rollout import reseed

            first_tid = args.calibration_task_id
            task_name = TASKS[first_tid]
            obs_interval = getattr(processor, "obs_delta", 1)
            obs_horizon = (getattr(processor, "num_obs_steps", 1) - 1) * obs_interval + 1
            frames = deque(maxlen=obs_horizon)
            actions = deque(maxlen=spec.chunk_size)
            with closing(simpler_env.make(task_name)) as env:
                reseed(args.seed)
                obs, _ = env.reset(seed=args.seed, options={"reconfigure": True})
                for step in range(min(args.max_steps, 12)):
                    shared.check_stop(args.stop_file, step)
                    rgb = get_image_from_maniskill2_obs_dict(env, obs)
                    instruction = env.get_language_instruction()
                    img = camera_image(rgb)
                    if not frames:
                        frames.extend([img] * (obs_horizon - 1))
                    frames.append(img)
                    act = predict_action(vla, processor, list(frames)[::obs_interval], instruction, device, actions)
                    obs, _, success, truncated, _ = env.step(act)
                    if success or truncated:
                        break

    options = shared.task_options(
        args, spec, vla, quantize(vla, args.quant, calibrate_fn=calibrate_fn), EXCLUDED, "spatialvla.simpler",
        max_steps=args.max_steps, initial_state_source="env.reset", unnorm_key=UNNORM_KEY,
        action_ensemble_temp=ENSEMBLE_TEMP,
    )
    for tid, checkpoint in tasks.items():
        shared.check_stop(args.stop_file)
        task_name = TASKS[tid]
        result = TaskResult(task_id=tid, task_description=task_name, **options)
        with closing(simpler_env.make(task_name)) as env, torch.inference_mode():
            shared.run_episodes(args, result, checkpoint,
                                lambda i: rollout(args, env, result, vla, processor, device, i))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shared.add_arguments(parser, trials=6, checkpoint=CHECKPOINT)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--model", choices=("spatialvla",), default="spatialvla")
    parser.add_argument("--suite", choices=(SUITE,), default=SUITE)
    parser.add_argument("--benchmark", choices=("simpler",), default="simpler")
    parser.set_defaults(tasks=",".join(TASKS))
    args = parser.parse_args()
    if args.aggregate_report:
        return shared.aggregate(args)
    tasks = [name.strip() for name in args.tasks.split(",")]
    if args.trials < 1 or args.max_steps < 1 or not set(tasks).issubset(TASKS):
        parser.error(f"Use positive --trials and --max-steps with tasks from {', '.join(TASKS)}")
    shared.run_pending(args, [TASKS.index(name) for name in tasks], evaluate)


if __name__ == "__main__":
    main()
