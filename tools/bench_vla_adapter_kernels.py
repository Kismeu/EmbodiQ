"""Measure real batch=1 latency (P50/P95) and VRAM across kernels on VLA-Adapter."""
import copy, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/workspace/emb_env/VLA-Adapter")
sys.path.insert(0, "/workspace/embodiq/src")

from embodiq.quant.api import make_quant_apply
from embodiq.quant.spec import QuantSpec
from experiments.robot.libero.run_libero_eval import (
    GenerateConfig, check_unnorm_key, get_libero_env,
    get_libero_dummy_action, prepare_observation, initialize_model,
)
from experiments.robot.robot_utils import get_action, get_image_resize_size
from libero.libero import benchmark

CHECKPOINT = "/workspace/emb_env/checkpoints/LIBERO-Long-Pro"
OUT_JSON = Path("/workspace/embodiq/results/kernel_bench_vla_adapter_v1.json")
OUT_MD = Path("/workspace/embodiq/results/kernel_bench_vla_adapter_v1.md")


def measure(cfg, model, action_head, proprio, processor, obs, desc, resize, warmup=10, iters=40):
    torch.cuda.reset_peak_memory_stats()
    observation, _ = prepare_observation(obs, resize)
    times = []
    for i in range(warmup + iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        get_action(cfg, model, observation, desc, processor=processor,
                   action_head=action_head, proprio_projector=proprio, use_minivlm=cfg.use_minivlm)
        torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    weights_b = sum(p.numel() * p.element_size() for m in (model, action_head, proprio) if m is not None for p in m.parameters())
    buffers_b = sum(b.numel() * b.element_size() for m in (model, action_head, proprio) if m is not None for b in m.buffers())
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "weights_mib": (weights_b + buffers_b) / 2**20,
        "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        "iters": iters,
    }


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
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(0)
    env, desc = get_libero_env(task, "openvla", resolution=cfg.env_img_res)
    resize = get_image_resize_size(cfg)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(cfg.num_steps_wait):
        obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
    env.close()

    calib = torch.load("/workspace/embodiq/results/vla_adapter_long_calib.pt", map_location="cpu", weights_only=True)
    scopes = {"llm", "vision_dino", "vision_siglip", "projector", "action_head"}
    configs = [
        ("fp16", None, False),
        ("rtn_tinygemm", QuantSpec("rtn", group_size=128, kernel="auto"), False),
        ("rtn_triton", QuantSpec("rtn", group_size=128, kernel="triton"), False),
        ("smoothquant_int8", QuantSpec("smoothquant", w_bit=8, kernel="auto"), True),
        ("fp8_e4m3fn", QuantSpec("fp8", w_bit=8, kernel="auto"), True),
    ]
    rows = {}
    for label, spec, need_cal in configs:
        print(f"=== BENCH {label} ===", flush=True)
        model, action_head, proprio, _, processor = initialize_model(cfg)
        check_unnorm_key(cfg, model)
        try:
            if spec is not None:
                apply_q = make_quant_apply(spec, scopes=scopes, calibration=calib if need_cal else None, verbose=False)
                apply_q({"model": model, "action_head": action_head, "proprio_projector": proprio}, "vla_adapter")
            res = measure(cfg, model, action_head, proprio, processor, obs, desc, resize)
            rows[label] = res
            print(label, res, flush=True)
        except Exception as exc:
            rows[label] = {"error": f"{type(exc).__name__}: {exc}"}
            print(label, "FAILED:", exc, flush=True)
        del model, action_head, proprio
        torch.cuda.empty_cache()

    base_p50 = rows["fp16"]["p50_ms"]
    base_mem = rows["fp16"]["weights_mib"]
    doc = {
        "schema": "kernel_bench_v1",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "checkpoint": CHECKPOINT,
        "batch_size": 1,
        "results": rows,
    }
    OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n")
    lines = [
        "# VLA-Adapter 真实内核延迟与显存对比（batch=1, A800-SXM4-80GB）",
        "",
        f"- 硬件：，PyTorch ，warmup=10, timed=40 queries",
        "",
        "| 配置 | P50 (ms) | P95 (ms) | 相对 FP16 加速 | 权重+Buffer (MiB) | 压缩比 | 峰值显存 (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in rows.items():
        if "error" in r:
            lines.append(f"| {k} | ERROR | — | — | — | — | {r[error]} |")
        else:
            lines.append(f"| {k} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {base_p50/r['p50_ms']:.2f}× | {r['weights_mib']:.1f} | {base_mem/r['weights_mib']:.2f}× | {r['peak_alloc_mib']:.1f} |")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(OUT_MD.read_text(), flush=True)


if __name__ == "__main__":
    main()
