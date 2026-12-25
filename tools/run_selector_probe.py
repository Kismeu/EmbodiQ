"""Unified per-model/benchmark bidirectional + interaction layer selector and closed-loop drift probe."""
from __future__ import annotations

from embodiq.backends.compat import tf_cpu_guard
tf_cpu_guard.apply()

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from embodiq.benchmarks.registry import get_benchmark
from embodiq.core.rollout import build_observation
from embodiq.entry.run_adapter import MODEL_SCOPES, policy_class
from embodiq.quant.api import make_quant_apply
from embodiq.quant.calib_probe import CalibDriftProbe
from embodiq.quant.layer_selector import LayerSelector, select_keep_layers
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantSpec


def tensors(v):
    if torch.is_tensor(v):
        yield v
    elif isinstance(v, (tuple, list)):
        for x in v:
            yield from tensors(x)


class ActionProbe(nn.Module):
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


def step_window(policy, factory, suite: str, task_id: int, steps: int = 12) -> dict:
    desc = factory.task_description(suite, task_id)
    state = factory.initial_states(suite, task_id, 1)[0]
    env, _ = factory.make(suite, task_id, resolution=policy.spec.env_resolution, seed=42)
    try:
        env.reset()
        raw = env.set_init_state(state)
        dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        for _ in range(10):
            raw, _, done, _ = env.step(dummy)
        policy.reset(task_id=task_id, episode_idx=0, task_description=desc, seed=42)
        done = False
        frames = 0
        while frames < steps and not done:
            obs = build_observation(raw, frames, desc)
            chunk = policy.act(obs)
            for j in range(chunk.num_valid):
                raw, _, done, _ = env.step(np.asarray(chunk.actions[j], dtype=np.float64).tolist())
                frames += 1
                if done or frames >= steps:
                    break
        return {"steps": frames, "done": bool(done)}
    finally:
        env.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("vla_adapter", "openvla"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--benchmark", default="libero", choices=("libero", "liberoplus"))
    ap.add_argument("--benchmark-manifest", type=Path)
    ap.add_argument("--liberoplus-root", type=Path, default=Path("/workspace/emb_env/LIBERO-plus"))
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--scene-name", required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--budget", type=float, default=0.05)
    args = ap.parse_args()

    if args.benchmark == "liberoplus":
        adapter = get_benchmark("liberoplus")
        factory = adapter.factory(args.benchmark_manifest, args.liberoplus_root, args.model)
        task_id = factory.task_ids(args.suite)[0]
    else:
        PolicyClass = policy_class(args.model, args.repo_root)
        factory = get_benchmark("libero").factory(args.model)
        task_id = 0
    PolicyClass = policy_class(args.model, args.repo_root)

    policy = PolicyClass(args.checkpoint, args.suite, device_index=0)
    policy.load()
    model = policy.model

    linear = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    raw_candidates = [
        n for n, m in linear.items()
        if (n.startswith("language_model.model.layers.") or n.startswith("vision_backbone."))
        and m.in_features % 128 == 0 and m.weight.numel() >= (1 << 16)
    ]

    # 1. Collect activation bounds over 6 rollout steps
    rows = {n: 0.0 for n in raw_candidates}
    calls = {n: 0 for n in raw_candidates}
    handles = []
    for n in raw_candidates:
        def _mk(name):
            def _h(_, __, out):
                vals = [x.detach().float().abs().max().item() for x in tensors(out)]
                if vals:
                    rows[name] = max(rows[name], max(vals))
                    calls[name] += 1
            return _h
        handles.append(model.get_submodule(n).register_forward_hook(_mk(n)))
    try:
        step_window(policy, factory, args.suite, task_id, steps=6)
    finally:
        for h in handles:
            h.remove()
    active = [n for n in raw_candidates if calls[n] > 0]
    bounds = {n: max(rows[n], 1e-6) for n in active}
    candidates = [n for n in active if n.startswith("language_model.model.layers.")]
    probe_names = [f"model.{n}" for n in candidates]
    params = {f"model.{n}": linear[n].weight.numel() for n in candidates}
    print(f"[{args.scene_name}] active_candidates={len(candidates)} params={sum(params.values()):,}", flush=True)

    # 2. Capture multimodal language-backbone prefill embeddings over 12 steps
    saved = []
    def tap(_, a, kw):
        emb = kw.get("inputs_embeds")
        if emb is None or emb.shape[1] < 16:
            return
        mask = kw.get("attention_mask")
        if mask is None:
            mask = torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device)
        saved.append({"inputs_embeds": emb.detach().clone(), "attention_mask": mask.detach().clone()})
    h_tap = model.language_model.register_forward_pre_hook(tap, with_kwargs=True)
    try:
        step_window(policy, factory, args.suite, task_id, steps=12)
    finally:
        h_tap.remove()
    min_seq = min(x["inputs_embeds"].shape[1] for x in saved)
    fp_items = {
        "inputs_embeds": torch.cat([x["inputs_embeds"][:, -min_seq:, :] for x in saved], dim=0),
        "attention_mask": torch.cat([x["attention_mask"][:, -min_seq:] for x in saved], dim=0),
    }

    # 3. Stage 1 Taylor screen + Stage 2 bidirectional replay & KxK interaction matrix
    spec = QuantSpec("rtn", group_size=128, kernel="tinygemm")
    build = get_method("rtn").build
    probe = ActionProbe(model)
    t0 = time.perf_counter()
    selector = LayerSelector(probe, lambda layer, _: build(layer, spec, None), probe_names)
    taylor = selector.screen({args.scene_name: fp_items}, top_m=24)
    diagnostic = selector.verify(top_k=8)
    fine = select_keep_layers(diagnostic["scenes"], params, args.budget)
    sel_sec = time.perf_counter() - t0

    row = diagnostic["scenes"][args.scene_name]
    iso_err = row["isolated"]
    budget_params = int(sum(params.values()) * args.budget)
    ordered_iso = sorted(iso_err, key=lambda n: iso_err[n] / params[n], reverse=True)
    isolated, used = [], 0
    for name in ordered_iso:
        if iso_err[name] > 0 and used + params[name] <= budget_params:
            isolated.append(name)
            used += params[name]

    def _keep_doc(names, src):
        clean = [n if n.startswith("model.") else "model." + n for n in names]
        return {
            "schema": "embodiq/keep_bf16/1",
            "keep_bf16": clean,
            "budget": args.budget,
            "budget_params": budget_params,
            "kept_params": sum(params[n] for n in names),
            "source": src,
            "checkpoint": str(args.checkpoint),
        }

    iso_doc = _keep_doc(isolated, f"isolated single-layer MAE per param on {args.scene_name}")
    fine_doc = _keep_doc(fine["keep_bf16"], f"bidirectional replay + cross-layer interaction on {args.scene_name}")
    Path(f"{args.out_prefix}_keep_isolated.json").write_text(json.dumps(iso_doc, indent=2) + "\n")
    Path(f"{args.out_prefix}_keep_fine.json").write_text(json.dumps(fine_doc, indent=2) + "\n")

    # 4. Stage 3 Closed-loop rollout drift: FP16 vs in-place RTN quantized model
    with CalibDriftProbe(model, bounds) as fp_probe:
        fp_rollout = step_window(policy, factory, args.suite, task_id, steps=12)
    apply_q = make_quant_apply(spec, scopes=set(MODEL_SCOPES[args.model]), verbose=False)
    apply_q(policy.quantization_roots(), args.model)
    with CalibDriftProbe(model, bounds) as q_probe:
        rtn_rollout = step_window(policy, factory, args.suite, task_id, steps=12)

    fp_drift = {k: v for k, v in fp_probe.summary(sort=True).items() if v["calls"] > 0}
    q_drift = {k: v for k, v in q_probe.summary(sort=True).items() if v["calls"] > 0}

    report = {
        "schema": f"{args.out_prefix.name}_selector_v1",
        "status": "measured",
        "checkpoint": str(args.checkpoint),
        "model_family": args.model,
        "model_format": "Prismatic OpenVLAForActionPrediction",
        "selector_target": "language backbone action-token hidden states on captured multimodal embeddings",
        "visual_drift_layers": len(active) - len(candidates),
        "benchmark": args.benchmark,
        "task_suite": args.suite,
        "task_id": task_id,
        "rollout_frames": int(fp_items["inputs_embeds"].shape[0]),
        "quantizer": "rtn",
        "format": "W4A16",
        "group_size": 128,
        "kernel": "tinygemm",
        "budget": args.budget,
        "candidate_layers": len(candidates),
        "candidate_params": sum(params.values()),
        "params": params,
        "selection_seconds": sel_sec,
        "taylor": taylor,
        "taylor_density": selector.density,
        "diagnostics": diagnostic,
        "keep_isolated": iso_doc,
        "keep_fine": fine_doc,
        "fp_drift": {"fp_rollout_12steps": fp_drift},
        "closed_loop": {"fp16": fp_rollout, "rtn_w4": rtn_rollout},
        "methods": {"rtn": {"drift": {"rtn_rollout_12steps": q_drift}}},
        "provenance": {"environment": "/opt/embodiq_eval_venv/bin/python"},
    }
    out_json = Path(f"{args.out_prefix}_selector_v1.json")
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"DONE {out_json.name} in {sel_sec:.2f}s: iso={len(iso_doc['keep_bf16'])} fine={len(fine_doc['keep_bf16'])}", flush=True)
    policy.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
