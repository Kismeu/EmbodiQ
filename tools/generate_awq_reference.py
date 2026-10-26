"""AWQ artifact for VLA-Adapter following the reference algorithm (see embodiq.quant.awq_official).

    python tools/generate_awq_reference.py --suite libero_goal \
        --checkpoint /data/jyc/data/VLA-Adapter/LIBERO-Goal-Pro --repo-root <VLA-Adapter> \
        --out artifacts/awq_reference/vla_adapter/libero_goal.pt [--samples 128]

Calibration frames are the training-demo calibration split (calib/observations_training_v1),
``--samples`` of them chosen evenly (the reference uses 128 samples). The artifact has the
evaluation format (embodiq/quant-artifact/1) and binds like any other AWQ artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="vla_adapter", choices=("vla_adapter",))
    ap.add_argument("--suite", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--observations", type=Path, default=ROOT / "calib/observations_training_v1")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--clip-rows", type=int, default=1024, help="input rows per layer for clipping (>= 512)")
    ap.add_argument("--scopes", default="llm,vision_dino,vision_siglip,projector,action_head")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists")
    if args.clip_rows < 512:
        ap.error("--clip-rows must be >= 512 (reference n_sample_token)")
    sys.path[:0] = [str(ROOT / "src"), str(args.repo_root.resolve())]
    import numpy as np
    import torch
    from embodiq.backends.compat import tf_cpu_guard
    tf_cpu_guard.apply()
    from embodiq.backends.adapter.policy import VLAAdapterPolicy
    from embodiq.core.rollout import build_observation
    from embodiq.quant.artifact import FORMAT, tensor_sha256
    from embodiq.quant.awq_official import (IMPLEMENTATION, CallCapture, clip_allowed, clip_for, resolve,
                                            search_group_scale, vla_adapter_groups)
    from embodiq.quant.calibration import ActivationCollector
    from embodiq.quant.spec import QuantSpec
    from embodiq.quant.walker import plan_quantization

    rows, manifests = [], []
    for task in range(10):
        mp = args.observations / args.suite / f"task{task}" / "manifest.json"
        m = json.loads(mp.read_text())
        manifests.append(mp)
        rows += [(mp, m, o) for o in m["observations"] if o["split"] == "calibration"]
    pick = sorted({int(i) for i in np.linspace(0, len(rows) - 1, min(args.samples, len(rows)))})
    rows = [rows[i] for i in pick]

    t0 = time.time()
    policy = VLAAdapterPolicy(str(args.checkpoint), args.suite, device_index=0)
    policy.load()
    try:
        roots = policy.quantization_roots()
        spec = QuantSpec(method="awq", w_bit=4, group_size=128)
        scopes = {x.strip() for x in args.scopes.split(",") if x.strip()}
        report = plan_quantization(roots, args.model, spec, enabled_scopes=scopes)
        int4 = [r.name for r in report.layers if r.decision == "int4"]
        groups, unscaled = vla_adapter_groups(int4)
        linears = {n: resolve(roots, n) for n in int4}
        inspect = {g.inspect: resolve(roots, g.inspect) for g in groups}
        print(f"{len(int4)} int4 layers, {len(groups)} groups, unscaled {len(unscaled)}; "
              f"capturing {len(rows)} frames for {len(inspect)} inspected modules", flush=True)
        rows_per_call = max(8, -(-args.clip_rows // len(rows)))
        with CallCapture(inspect) as cap, ActivationCollector(linears, max_rows=args.clip_rows,
                                                               rows_per_call=rows_per_call, seed=42) as col:
            for i, (mp, m, o) in enumerate(rows, 1):
                fp = mp.parent / o["file"]
                if sha_file(fp) != o["sha256"]:
                    raise ValueError(f"observation drift: {fp}")
                with np.load(fp, allow_pickle=False) as z:
                    raw = {k: z[k] for k in z.files}
                with torch.inference_mode():
                    policy.act(build_observation(raw, o["frame_id"], m["instruction"]))
                if i % 32 == 0:
                    print(f"  captured {i}/{len(rows)}", flush=True)
        stats = col.export(allow_missing=True)
        calls = cap.calls
        print(f"captured in {time.time() - t0:.0f}s", flush=True)

        scales, chosen = {}, {}
        last_use = {g.inspect: i for i, g in enumerate(groups)}
        for i, g in enumerate(groups):
            if g.linears[0] not in stats or not calls[g.inspect]:
                for n in g.linears:  # never executed (e.g. SigLIP attn_pool): neutral scale
                    unscaled.append(n)
                continue
            mean_abs = stats[g.linears[0]]["mean_abs"]
            for n in g.linears[1:]:
                if not torch.allclose(stats[n]["mean_abs"], mean_abs, rtol=1e-3, atol=1e-6):
                    raise ValueError(f"group {g.inspect}: {n} does not share its input")
            best = search_group_scale(inspect[g.inspect], [linears[n] for n in g.linears], calls[g.inspect],
                                      mean_abs)
            for n in g.linears:
                scales[n] = best["scale"]
            chosen[g.inspect + ":" + ",".join(x.rsplit(".", 1)[-1] for x in g.linears)] = {
                "ratio": best["ratio"], "loss": best["loss"], "rtn_loss": best["rtn_loss"], "n_calls": best["n_calls"]}
            if last_use[g.inspect] == i:
                calls[g.inspect] = []  # free captured inputs
            if (i + 1) % 25 == 0:
                print(f"  searched {i + 1}/{len(groups)} groups ({time.time() - t0:.0f}s)", flush=True)

        layers, clipped = {}, 0
        for n in int4:
            layer = linears[n]
            scale = scales.get(n, torch.ones(layer.in_features))
            clip = None
            if n in stats and clip_allowed(n):
                clip = clip_for(layer, stats[n]["samples"], scale)
                clipped += 1
            layers[n] = {"weight_sha256": tensor_sha256(layer.weight), "bias_sha256": tensor_sha256(layer.bias),
                         "input_scale": scale.float().cpu(), "clip_max": None if clip is None else clip.cpu()}
        ckpt_hash = hashlib.sha256(json.dumps({p.name: sha_file(p) for p in sorted(args.checkpoint.rglob("*"))
                                               if p.is_file()}, sort_keys=True).encode()).hexdigest()
        cal_hash = hashlib.sha256("".join(sha_file(p) for p in manifests).encode()).hexdigest()
        payload = {
            "format": FORMAT, "method": "awq", "implementation": IMPLEMENTATION, "implementation_version": "1",
            "producer_code_sha256": sha_file(Path(__file__)), "model_family": args.model, "suite": args.suite,
            "w_bit": 4, "group_size": 128, "source_checkpoint_sha256": ckpt_hash,
            "calibration": {"manifest_sha256": cal_hash, "n_calibration": len(rows), "n_development": 0,
                            "source": str(args.observations), "selection": "evenly spaced over the calibration split"},
            "scope": sorted(scopes), "layers": layers, "created": time.strftime("%FT%T%z"), "formal": True,
            "unobserved_layers": sorted(set(unscaled)),
            "reference": {"algorithm": "mit-han-lab/llm-awq auto_scale + auto_clip", "groups": chosen,
                          "clipped_layers": clipped, "scale_application": "runtime 1/s per linear (equivalent to folding)"},
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, args.out)
        rtn_groups = sum(1 for v in chosen.values() if v["ratio"] == 0)
        print(f"wrote {args.out}: {len(layers)} layers, {len(chosen)} groups ({rtn_groups} chose ratio 0), "
              f"{clipped} clipped, {time.time() - t0:.0f}s total", flush=True)
    finally:
        policy.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
