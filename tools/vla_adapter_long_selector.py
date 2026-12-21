"""One-task Long-Pro closed-loop range probe and layer selection.
Run with /opt/embodiq_eval_venv/bin/python from /workspace/emb_env/VLA-Adapter.
"""
import copy, json, sys, time
from pathlib import Path
sys.path.insert(0, "/workspace/emb_env/VLA-Adapter")
sys.path.insert(0, "/workspace/embodiq/src")
import numpy as np
import torch
from torch import nn

from embodiq.quant.calib_probe import CalibDriftProbe
from embodiq.quant.layer_selector import LayerSelector, select_keep_layers
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantSpec
from embodiq.quant.api import make_quant_apply
from experiments.robot.libero.run_libero_eval import (
    GenerateConfig, check_unnorm_key,
    get_libero_env, get_libero_dummy_action, prepare_observation, process_action,
    initialize_model,
)
from experiments.robot.robot_utils import get_action, get_image_resize_size
from libero.libero import benchmark

ROOT = Path("/workspace/embodiq")
OUT = ROOT / "results"
CHECKPOINT = Path("/workspace/emb_env/checkpoints/LIBERO-Long-Pro")
KEEP_ISO = OUT / "vla_adapter_long_keep_isolated.json"
KEEP_FINE = OUT / "vla_adapter_long_keep_fine.json"
REPORT = OUT / "vla_adapter_long_selector_v1"
BUDGET = 0.05


def tensors(v):
    if torch.is_tensor(v):
        yield v
    elif isinstance(v, (tuple, list)):
        for x in v:
            yield from tensors(x)


def run_window(cfg, model, action_head, proprio, processor, initial_state, steps=12):
    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = task_suite.get_task(0)
    env, desc = get_libero_env(task, "openvla", resolution=cfg.env_img_res)
    resize = get_image_resize_size(cfg)
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(cfg.num_steps_wait):
        obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
    done = False
    frames = 0
    for _ in range(steps):
        frames += 1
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
    return {"steps": frames, "done": bool(done)}


class ActionProbe(nn.Module):
    """Differentiable language-backbone hidden states on captured multimodal tokens."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, **batch):
        out = self.model.language_model(
            inputs_embeds=batch["inputs_embeds"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        return out.hidden_states[-1][:, -8:, :].float()
 
 
def capture_inputs(cfg, model, action_head, proprio, processor, initial_state, steps=6):
    saved = []
    def tap(_, args, kwargs):
        saved.append({
            "inputs_embeds": kwargs["inputs_embeds"].detach().clone(),
            "attention_mask": kwargs["attention_mask"].detach().clone(),
        })
    handle = model.language_model.register_forward_pre_hook(tap, with_kwargs=True)
    try:
        run_window(cfg, model, action_head, proprio, processor, initial_state, steps=steps)
    finally:
        handle.remove()
    return {k: torch.cat([x[k] for x in saved], dim=0) for k in saved[0]}


def collect_bounds(cfg, model, action_head, proprio, processor, initial_state, names, steps=6):
    rows = {n: 0.0 for n in names}
    calls = {n: 0 for n in names}
    handles = []

    def hook(name):
        def f(_, __, out):
            vals = [x.detach().float().abs().max().item() for x in tensors(out)]
            if vals:
                rows[name] = max(rows[name], max(vals))
                calls[name] += 1
        return f

    for n in names:
        handles.append(model.get_submodule(n).register_forward_hook(hook(n)))
    try:
        run_window(cfg, model, action_head, proprio, processor, initial_state, steps=steps)
    finally:
        for h in handles:
            h.remove()
    active = [n for n in names if calls[n] > 0]
    return active, {n: max(rows[n], 1e-6) for n in active}


def save_keep(path, names, params, budget_params, source):
    clean = [n if n.startswith("model.") else "model." + n for n in names]
    doc = {
        "schema": "embodiq/keep_bf16/1",
        "keep_bf16": clean,
        "budget": BUDGET,
        "budget_params": budget_params,
        "kept_params": sum(params[n] for n in names),
        "source": source,
        "checkpoint": str(CHECKPOINT),
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def main():
    if not (CHECKPOINT / "model.safetensors").exists():
        print("SKIP: checkpoint model.safetensors is not ready", flush=True)
        return
    cfg = GenerateConfig(
        model_family="openvla",
        pretrained_checkpoint=str(CHECKPOINT),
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
    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    initial = task_suite.get_task_init_states(0)[0]

    linear = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    raw_candidates = [
        n for n, m in linear.items()
        if (n.startswith("language_model.model.layers.") or n.startswith("vision_backbone."))
        and m.in_features % 128 == 0 and m.weight.numel() >= (1 << 16)
    ]
    active, bounds = collect_bounds(cfg, model, action_head, proprio, processor, initial, raw_candidates, steps=6)
    candidates = [n for n in active if n.startswith("language_model.model.layers.")]
    probe_names = [f"model.{n}" for n in candidates]
    params = {f"model.{n}": linear[n].weight.numel() for n in candidates}
    print("checkpoint", CHECKPOINT, "active_candidates", len(candidates), "params", sum(params.values()), flush=True)

    fp_items = capture_inputs(cfg, model, action_head, proprio, processor, initial, steps=12)

    spec = QuantSpec("rtn", group_size=128, kernel="tinygemm")
    build = get_method("rtn").build
    probe = ActionProbe(model)

    started = time.perf_counter()
    selector = LayerSelector(probe, lambda layer, _: build(layer, spec, None), probe_names)
    taylor = selector.screen({"long_fp": fp_items}, top_m=24)
    diagnostic = selector.verify(top_k=8)
    fine = select_keep_layers(diagnostic["scenes"], params, BUDGET)

    row = diagnostic["scenes"]["long_fp"]
    iso_err = row["isolated"]
    budget_params = int(sum(params.values()) * BUDGET)
    ordered_iso = sorted(iso_err, key=lambda n: iso_err[n] / params[n], reverse=True)
    isolated = []
    used = 0
    for name in ordered_iso:
        if iso_err[name] > 0 and used + params[name] <= budget_params:
            isolated.append(name)
            used += params[name]

    iso_doc = save_keep(KEEP_ISO, isolated, params, budget_params, "isolated single-layer MAE per param on LIBERO-Long rollout frames")
    fine_doc = save_keep(KEEP_FINE, fine["keep_bf16"], params, budget_params, "Taylor total+density shortlist, bidirectional replay, interaction on LIBERO-Long rollout frames")

    # Closed-loop rollout drift: FP16 vs real quantized model
    q_model = copy.deepcopy(model)
    apply_q = make_quant_apply(spec, scopes={"llm", "vision_dino", "vision_siglip"}, verbose=False)
    apply_q({"vla": q_model}, "vla_adapter")
    with CalibDriftProbe(model, bounds) as fp_probe:
        fp_rollout = run_window(cfg, model, action_head, proprio, processor, initial, steps=12)
    with CalibDriftProbe(q_model, bounds) as q_probe:
        rtn_rollout = run_window(cfg, q_model, action_head, proprio, processor, initial, steps=12)

    fp_drift = {k: v for k, v in fp_probe.summary(sort=True).items() if v["calls"] > 0}
    q_drift = {k: v for k, v in q_probe.summary(sort=True).items() if v["calls"] > 0}
    top_q_drift = sorted(q_drift.items(), key=lambda x: x[1]["max_ratio"], reverse=True)[:10]

    report = {
        "schema": "vla_adapter_long_selector_v1",
        "status": "measured",
        "checkpoint": str(CHECKPOINT),
        "model_family": "openvla",
        "model_format": "Prismatic OpenVLAForActionPrediction",
        "selector_target": "language backbone action-token hidden states on captured multimodal embeddings",
        "visual_drift_layers": len(active) - len(candidates),
        "task_suite": "libero_10",
        "task_id": 0,
        "rollout_frames": int(fp_items["inputs_embeds"].shape[0]),
        "quantizer": "rtn",
        "format": "W4A16",
        "group_size": 128,
        "kernel": "tinygemm",
        "budget": BUDGET,
        "candidate_layers": len(candidates),
        "candidate_params": sum(params.values()),
        "params": params,
        "selection_seconds": time.perf_counter() - started,
        "taylor": taylor,
        "taylor_density": selector.density,
        "diagnostics": diagnostic,
        "keep_isolated": iso_doc,
        "keep_fine": fine_doc,
        "fp_drift": {"fp_rollout_12steps": fp_drift},
        "closed_loop": {"fp16": fp_rollout, "rtn_w4": rtn_rollout},
        "methods": {
            "rtn": {
                "drift": {"rtn_rollout_12steps": q_drift},
            }
        },
        "provenance": {"environment": "/opt/embodiq_eval_venv/bin/python"},
    }
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# VLA-Adapter LIBERO-Long-Pro 逐层选层与真实闭环 Rollout 量程溢出",
        "",
        "- 权重格式：OpenVLA/Prismatic（官方 VLA-Adapter loader）",
        f"- 选层目标：语言主干动作 token hidden states，视觉候选层用于闭环量程漂移",
        f"- 活跃候选层数：{len(candidates)}（{sum(params.values()):,} 参数），5% 保留预算 = {budget_params:,} 参数",
        f"- 选层总耗时：{report['selection_seconds']:.2f}s",
        f"- Isolated Top-5%：{len(iso_doc['keep_bf16'])} 层（{iso_doc['kept_params']:,} 参数）",
        f"- Fine + Interaction Top-5%：{len(fine_doc['keep_bf16'])} 层（{fine_doc['kept_params']:,} 参数）",
        "",
        "## RTN 闭环 Rollout 相对 FP16 校准量程的 Top-10 溢出层",
        "",
        "| 层 | max_ratio | clip_rate |",
        "|---|---:|---:|",
    ]
    for name, d in top_q_drift:
        lines.append(f"| {name} | {d['max_ratio']:.4f}x | {d['clip_rate']:.6%} |")
    REPORT.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("DONE_LONG_SELECTOR:", len(iso_doc["keep_bf16"]), len(fine_doc["keep_bf16"]), "top_drift:", top_q_drift[:3], flush=True)


if __name__ == "__main__":
    main()
