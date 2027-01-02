"""Paired LeRobot evaluations on LIBERO and LIBERO-Plus. Select GPUs with CUDA_VISIBLE_DEVICES.
For pi0 and pi05 use LeRobot's fix/lerobot_openpi Transformers dependency.
For molmoact2 use the LeRobot checkpoint allenai/MolmoAct2-LIBERO-LeRobot.

Run once per method, then aggregate the parent directory (one report per suite):
    python tools/run_lerobot_quant_eval.py --model smolvla --checkpoint CKPT --quant fp16 --out runs/fp16
    python tools/run_lerobot_quant_eval.py --model smolvla --checkpoint CKPT --quant rtn --out runs/rtn
    python tools/run_lerobot_quant_eval.py --out runs --aggregate-report results/closed_loop_smolvla.json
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodiq import quant_eval as shared
from embodiq.quant_eval import aggregate, checkpoint_digest, task_complete

# LeRobot 0.4.4 uses 280 steps for Spatial as well as Object.
MAX_STEPS = {"libero_10": 520, "libero_spatial": 280, "libero_object": 280, "libero_goal": 300}
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
SETTLE_STEPS = 10
RESOLUTION = 256
EXCLUDED = (*shared.EXCLUDED, "action_out_proj")


def quantize(policy, method, excluded=EXCLUDED, calibrate_fn=None):
    return shared.quantize(policy, method, excluded, calibrate_fn=calibrate_fn)


def image_keys(config):
    """Return real views in checkpoint order and the shapes of any padded views."""
    features = getattr(config, "image_keys", None) or getattr(config, "image_features", None)
    if not features:
        features = {key: f for key, f in config.input_features.items()
                    if getattr(f, "type", None) == "VISUAL" or key.startswith("observation.images.")}
    cameras, empty = [], {}
    for key in features:
        if key.split(".")[-1].startswith("empty_camera"):
            feature = features[key] if isinstance(features, dict) else None
            empty[key] = getattr(feature, "shape", None)
        else:
            cameras.append(key)
    return cameras[:len(CAMERAS)], empty


def fill_empty(raw, keys, empty, *, batched=False):
    import torch

    for key, shape in empty.items():
        example = raw[keys[0]]
        size = ((1,) if batched else ()) + tuple(shape) if shape else example.shape
        raw[key] = torch.zeros(size, dtype=example.dtype)
    return raw


def observation(obs, image_keys, description):
    import torch
    from embodiq.core.rollout import proprio_of

    raw = {"observation.state": torch.from_numpy(proprio_of(obs)), "task": description}
    for key, camera in zip(image_keys, CAMERAS):
        image = torch.from_numpy(obs[camera][::-1, ::-1].copy())
        raw[key] = image.permute(2, 0, 1).float().div_(255.0)
    return raw


def xvla_observation(obs, image_keys, description, controller):
    """The X-VLA LIBERO processor owns camera orientation and 6D rotation encoding."""
    import torch

    eef = {"pos": torch.as_tensor(obs["robot0_eef_pos"])[None], "mat": torch.as_tensor(controller.ee_ori_mat)[None]}
    raw = {"observation.robot_state": {"eef": eef}, "task": [description]}
    for key, camera in zip(image_keys, CAMERAS):
        raw[key] = torch.from_numpy(obs[camera].copy()).permute(2, 0, 1)[None].float().div_(255.0)
    return raw


def rollout(env, policy, select_action, result, episode_idx, state, stop_file=None, capture=None):
    import numpy as np
    from embodiq.core.rollout import reseed
    from embodiq.core.types import EpisodeRecord, EpisodeStatus

    seed = result.protocol_fields["seed_base"] + episode_idx
    reseed(seed)
    env.seed(seed)
    env.reset()
    init_sha = hashlib.sha256(np.asarray(state, dtype=np.float64).tobytes()).hexdigest()
    obs = env.set_init_state(state)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    if result.spec.extra.get("control_mode") == "absolute":
        env.robots[0].controller.use_delta = False
    policy.reset()
    if capture:
        capture(env, obs)

    latencies = []
    env_time = 0.0
    for step in range(MAX_STEPS[result.task_suite]):
        shared.check_stop(stop_file, step)
        start = perf_counter()
        act = select_action(obs, result.task_description, env)
        if act.shape != (7,) or not np.isfinite(act).all():
            raise ValueError("Expected a finite 7D LIBERO action")
        # Only the first select_action in each chunk queries the model.
        if step % result.spec.default_replan_steps == 0:
            latencies.append(perf_counter() - start)

        start = perf_counter()
        obs, _, done, _ = env.step(act)
        success = env.check_success()
        env_time += perf_counter() - start
        if capture:
            capture(env, obs, act)
        if done or success:
            break

    return EpisodeRecord(
        episode_idx=episode_idx, seed=seed, env_steps=step + 1, n_queries=len(latencies),
        status=EpisodeStatus.SUCCESS if success else EpisodeStatus.TIMEOUT,
        query_latency_s=latencies, env_step_s_total=env_time, aux={"initial_state_sha256": init_sha},
    )


def _local_molmoact2(cls, checkpoint, metadata, device):
    """Load the complete LeRobot export with 0.7.x, without fetching base weights.

    The sibling <checkpoint>-hf directory holds the original HF config, tokenizer
    and processor files only. The LeRobot safetensors contain the entire fine-tune.
    """
    import draccus
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from lerobot.policies.molmoact2.modeling_molmoact2 import (
        HFMolmoAct2Config, MolmoAct2ForConditionalGeneration,
    )

    fields = json.loads((checkpoint / "config.json").read_text())
    if fields.pop("type") != "molmoact2":
        raise ValueError(f"Expected a MolmoAct2 checkpoint in {checkpoint}")
    if "model_dtype" in fields:
        fields["dtype"] = fields.pop("model_dtype")
        flags = ("enable_lora_vlm", "enable_lora_action_expert", "train_action_expert_only")
        if any(fields.pop(k, False) for k in flags):
            raise ValueError("This loader requires a full MolmoAct2 export")
        fields["train_mode_vlm"] = "fft"
    fields.update(device=device, checkpoint_path=str(metadata), inference_action_mode="continuous",
                  gradient_checkpointing=False, enable_inference_cuda_graph=False)
    config = draccus.decode(cls.config_class, fields)
    config.pretrained_path = checkpoint

    class LocalPolicy(cls):
        def _load_hf_model(self):
            hf = HFMolmoAct2Config.from_pretrained(str(metadata), local_files_only=True)
            if not hf.add_action_expert or hf.max_action_dim != config.expected_max_action_dim:
                raise ValueError("Incompatible MolmoAct2 action expert")
            # Avoid initializing or downloading a second 5B model. All keys and
            # tensor shapes must match before the policy can emit an action.
            with init_empty_weights():
                self.model = MolmoAct2ForConditionalGeneration(hf)
            weights = load_file(checkpoint / "model.safetensors", device=device)
            self.load_state_dict(weights, strict=True, assign=True)
            self._apply_bfloat16_parameter_policy()
            self._override_loaded_max_action_horizon(config.chunk_size)

    return LocalPolicy(config)


def load_policy(args):
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from embodiq.core.types import GripperConvention, PolicySpec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model == "pi0_fast":
        from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy
        cls = PI0FastPolicy
    else:
        from lerobot.policies.factory import get_policy_class
        cls = get_policy_class(args.model)
    overrides = {"device_processor": {"device": device}}
    if args.model == "molmoact2" and (metadata := Path(str(args.checkpoint) + "-hf")).is_dir():
        policy = _local_molmoact2(cls, Path(args.checkpoint), metadata, device)
        overrides["molmoact2_pack_inputs"] = {"checkpoint_path": str(metadata), "action_mode": "continuous"}
    else:
        policy = shared.load_lerobot_policy(cls, args)
    config = policy.config
    if args.model == "pi0_fast" and device == "cuda" and getattr(config, "dtype", None) in ("bfloat16", torch.bfloat16):
        policy = policy.to(device, dtype=torch.bfloat16).eval()
    else:
        policy = policy.to(device).eval()
    if args.model == "pi0_fast":
        config.validate_action_token_prefix = False
        if (getattr(config, "max_decoding_steps", None) or 256) > 64:
            config.max_decoding_steps = 64
    if args.model == "molmoact2":
        config.inference_action_mode = "continuous"
    ee6d = args.model == "xvla" and getattr(config, "action_mode", None) == "ee6d"
    if ee6d:
        from lerobot.policies.xvla.processor_xvla import make_xvla_libero_pre_post_processors
        env_pre, env_post = make_xvla_libero_pre_post_processors()
    pre, post = make_pre_post_processors(
        config, pretrained_path=args.checkpoint, preprocessor_overrides=overrides,
    )
    cameras, empty = image_keys(config)
    dtype = getattr(config, "dtype", None) or getattr(config, "model_dtype", None) or next(policy.parameters()).dtype
    chunk_size = getattr(config, "chunk_size", getattr(config, "n_action_steps", 1))
    extra = {"control_mode": "absolute"} if ee6d else {}
    if empty:
        extra["empty_camera_handling"] = "ee6d_placeholder" if ee6d else "policy_mask"
    spec = PolicySpec(
        model_id=args.model, family=args.model, checkpoint=args.checkpoint, quant_id=args.quant,
        cameras=("agentview", "wrist")[:len(cameras)], env_resolution=RESOLUTION, uses_proprio=True,
        chunk_size=chunk_size, default_replan_steps=getattr(config, "n_action_steps", chunk_size),
        gripper=GripperConvention.ENV_NATIVE_BINARIZED if ee6d else GripperConvention.ENV_NATIVE,
        torch_dtype=str(dtype).removeprefix("torch."), extra=extra,
    )

    def select_action(obs, description, env):
        if ee6d:
            raw = xvla_observation(obs, cameras, description, env.robots[0].controller)
            raw = env_pre(fill_empty(raw, cameras, empty, batched=True))
        else:
            raw = observation(obs, cameras, description)
        action = post(policy.select_action(pre(raw)))
        if ee6d:
            action = env_post({"action": action.float()})["action"]
        if action.ndim == 2:
            action = action[0]
        return action.detach().float().cpu().numpy()

    return policy, spec, select_action


def evaluate(args, tasks):
    policy, spec, select_action = load_policy(args)
    calibrate_fn = None
    if args.quant in shared.CALIBRATED_METHODS and tasks:
        def calibrate_fn():
            from embodiq.core.rollout import reseed

            first_tid = args.calibration_task_id
            env, description, states, _ = task_loader(args)(first_tid)
            with closing(env):
                reseed(args.seed)
                env.seed(args.seed)
                env.reset()
                obs = env.set_init_state(states[0])
                for _ in range(SETTLE_STEPS):
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                if spec.extra.get("control_mode") == "absolute":
                    env.robots[0].controller.use_delta = False
                policy.reset()
                warmup_steps = min(MAX_STEPS[args.suite], max(12, 8 * spec.default_replan_steps))
                for step in range(warmup_steps):
                    shared.check_stop(args.stop_file, step)
                    act = select_action(obs, description, env)
                    obs, _, done, _ = env.step(act)
                    if done or env.check_success():
                        break
            policy.reset()

    run_tasks(args, tasks, spec, policy, select_action,
              count=quantize(policy, args.quant, calibrate_fn=calibrate_fn),
              protocol_name="lerobot.libero", excluded=EXCLUDED)


def libero_task(suite, tid):
    import numpy as np
    import torch
    from numpy.core.multiarray import _reconstruct
    from libero.libero.envs import OffScreenRenderEnv

    # Newer torch.load defaults to weights-only for LIBERO's NumPy states.
    safe_globals = getattr(torch.serialization, "safe_globals", nullcontext)
    with safe_globals([
        (_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype, type(np.dtype("float64")),
    ]):
        states = suite.get_task_init_states(tid)
    description = suite.get_task(tid).language
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(tid),
                             camera_heights=RESOLUTION, camera_widths=RESOLUTION)
    return env, description, states


def task_loader(args):
    import torch

    if torch.cuda.is_available():
        os.environ.setdefault("MUJOCO_GL", "egl")
    if args.benchmark == "liberoplus":
        from embodiq.backends.libero_env import LiberoEnvFactory
        from embodiq.benchmarks.liberoplus import LiberoPlusEnvFactory
        factory = LiberoPlusEnvFactory(LiberoEnvFactory(), args.manifest, args.liberoplus_root)

        def load(tid):
            states = factory.initial_states(args.suite, tid, args.trials)
            env, description = factory.make(args.suite, tid, resolution=RESOLUTION, seed=args.seed)
            return env, description, states, factory.episode_aux(args.suite, tid)

        return load
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    return lambda tid: (*libero_task(suite, tid), {})


def run_tasks(args, tasks, spec, policy, select_action, *, count, protocol_name, excluded):
    import torch
    from embodiq.core.result import TaskResult

    load = task_loader(args)
    plus = args.benchmark == "liberoplus"
    if plus:
        protocol_name = protocol_name.replace(".libero", ".liberoplus")
    options = shared.task_options(
        args, spec, policy, count, excluded, protocol_name, max_steps=MAX_STEPS, num_steps_wait=SETTLE_STEPS,
        initial_state_source="init_states_file" if plus else "benchmark_api",
        **({"manifest_sha256": args.manifest_sha256} if plus else {}),
    )
    for tid, checkpoint in tasks.items():
        shared.check_stop(args.stop_file)
        env, description, states, aux = load(tid)

        with closing(env), torch.inference_mode():
            result = TaskResult(task_id=tid, task_description=description, **options)

            def episode(i):
                record = rollout(env, policy, select_action, result, i, states[i % len(states)], args.stop_file)
                record.aux.update(aux)
                return record

            shared.run_episodes(args, result, checkpoint, episode)


def run_cli(parser, evaluate, digest):
    shared.add_arguments(parser, trials=None)
    parser.add_argument("--suite", choices=MAX_STEPS, default="libero_10")
    parser.add_argument("--benchmark", choices=("libero", "liberoplus"), default="libero")
    parser.add_argument("--benchmark-manifest", type=Path)
    parser.add_argument("--liberoplus-root", type=Path)
    args = parser.parse_args()
    if args.aggregate_report:
        return aggregate(args)
    if not args.model or not args.checkpoint:
        parser.error("--model and --checkpoint are required for evaluation")
    if args.benchmark == "liberoplus":
        from embodiq.benchmarks import liberoplus
        if not args.benchmark_manifest:
            parser.error("--benchmark liberoplus requires --benchmark-manifest")
        if args.suite != "libero_10" or args.trials not in (None, 1):
            parser.error("Use --suite libero_10 with --trials 1 for LIBERO-Plus")
        args.trials = 1
        if args.liberoplus_root is None:
            cache = Path("/dev/shm/LIBERO-plus")
            args.liberoplus_root = cache if cache.is_dir() else liberoplus.default_root()
        args.manifest = liberoplus.load_manifest(args.benchmark_manifest)
        args.manifest_sha256 = args.manifest["sha256"]
        available = [t["task_id"] for t in args.manifest["tasks"] if t["suite"] == args.suite]
    else:
        if args.benchmark_manifest:
            parser.error("--benchmark-manifest applies to --benchmark liberoplus only")
        args.trials = 4 if args.trials is None else args.trials
        available = range(10)
    try:
        tasks = dict.fromkeys(map(int, args.tasks.split(",")) if args.tasks is not None else available)
    except ValueError:
        parser.error("--tasks must be a comma-separated list of task IDs")
    if args.trials < 1 or not tasks or not set(tasks).issubset(available):
        parser.error("Use positive --trials and task IDs in the selected benchmark")

    def worker(args, pending):
        if args.benchmark == "liberoplus":
            # The checkout must take precedence before LeRobot can import ordinary LIBERO.
            liberoplus.activate(args.liberoplus_root)
        evaluate(args, pending)

    shared.run_pending(args, tasks, worker, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("smolvla", "pi05", "pi0", "pi0_fast", "xvla", "molmoact2"))
    run_cli(parser, evaluate, checkpoint_digest)


if __name__ == "__main__":
    main()
