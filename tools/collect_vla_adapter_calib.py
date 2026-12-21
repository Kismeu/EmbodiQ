"""Collect shared deterministic per-layer calibration inputs for VLA-Adapter."""
import argparse, sys
from pathlib import Path
import torch

sys.path.insert(0, "/workspace/emb_env/VLA-Adapter")
sys.path.insert(0, "/workspace/embodiq/src")

from embodiq.quant.calibration import ActivationCollector
from embodiq.quant.walker import find_linear_leaves
from experiments.robot.libero.run_libero_eval import (
    GenerateConfig, check_unnorm_key, get_libero_env,
    get_libero_dummy_action, prepare_observation, process_action, initialize_model,
)
from experiments.robot.robot_utils import get_action, get_image_resize_size
from libero.libero import benchmark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/workspace/emb_env/checkpoints/LIBERO-Long-Pro")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=512)
    ap.add_argument("--rows-per-call", type=int, default=16)
    ap.add_argument("--out", default="/workspace/embodiq/results/vla_adapter_long_calib_512.pt")
    args = ap.parse_args()

    cfg = GenerateConfig(
        model_family="openvla",
        pretrained_checkpoint=args.checkpoint,
        task_suite_name=args.suite,
        num_images_in_input=2,
        num_open_loop_steps=1,
        use_l1_regression=True,
        use_minivlm=True,
        use_pro_version=True,
        env_img_res=256,
    )
    model, action_head, proprio, _, processor = initialize_model(cfg)
    check_unnorm_key(cfg, model)
    roots = {"model": model, "action_head": action_head, "proprio_projector": proprio}
    modules = {}
    for root_name, root in roots.items():
        if root is None:
            continue
        for name, mod in find_linear_leaves(root).items():
            modules[f"{root_name}.{name}"] = mod

    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    resize = get_image_resize_size(cfg)
    tids = [int(x) for x in args.tasks.split(",")]
    with ActivationCollector(modules, max_rows=args.max_rows, rows_per_call=args.rows_per_call, seed=42) as collector:
        for task_id in tids:
            task = task_suite.get_task(task_id)
            env, desc = get_libero_env(task, "openvla", resolution=cfg.env_img_res)
            env.reset()
            obs = env.set_init_state(task_suite.get_task_init_states(task_id)[0])
            for _ in range(cfg.num_steps_wait):
                obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            for _ in range(args.steps):
                observation, _ = prepare_observation(obs, resize)
                action = get_action(
                    cfg, model, observation, desc,
                    processor=processor, action_head=action_head,
                    proprio_projector=proprio, use_minivlm=cfg.use_minivlm,
                )
                obs, _, done, _ = env.step(process_action(action[0], cfg.model_family).tolist())
                if done:
                    break
            env.close()
            print(f"collected task {task_id}", flush=True)

    exported = collector.export(allow_missing=True)
    out = Path(args.out)
    torch.save(exported, out)
    dead = sum(1 for v in exported.values() if int((v["samples"].float().abs().amax(0) < 1e-5).sum()) > 0)
    print(f"SAVED {out} layers={len(exported)} layers_with_dead_ch={dead} size_mb={out.stat().st_size / 2**20:.1f}", flush=True)


if __name__ == "__main__":
    main()
