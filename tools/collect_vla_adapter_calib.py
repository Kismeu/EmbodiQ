"""Collect shared deterministic per-layer calibration inputs for VLA-Adapter."""
import sys
from pathlib import Path
import torch
from torch import nn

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

CHECKPOINT = "/workspace/emb_env/checkpoints/LIBERO-Long-Pro"
OUT = Path("/workspace/embodiq/results/vla_adapter_long_calib.pt")


def main():
    cfg = GenerateConfig(
        model_family="openvla",
        pretrained_checkpoint=CHECKPOINT,
        task_suite_name="libero_10",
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

    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    resize = get_image_resize_size(cfg)
    with ActivationCollector(modules, max_rows=64, rows_per_call=8, seed=42) as collector:
        for task_id in (0, 1):
            task = task_suite.get_task(task_id)
            env, desc = get_libero_env(task, "openvla", resolution=cfg.env_img_res)
            env.reset()
            obs = env.set_init_state(task_suite.get_task_init_states(task_id)[0])
            for _ in range(cfg.num_steps_wait):
                obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            for _ in range(8):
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

    exported = collector.export(allow_missing=True)
    torch.save(exported, OUT)
    print(f"SAVED {OUT} layers={len(exported)} size_mb={OUT.stat().st_size / 2**20:.1f}", flush=True)


if __name__ == "__main__":
    main()
