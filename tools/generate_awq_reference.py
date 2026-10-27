"""AWQ artifact for VLA-Adapter, OpenVLA or FastWAM following the reference algorithm (see embodiq.quant.awq_official).

    python tools/generate_awq_reference.py --suite libero_goal \
        --checkpoint /data/jyc/data/VLA-Adapter/LIBERO-Goal-Pro --repo-root <VLA-Adapter> \
        --out artifacts/awq_reference/vla_adapter/libero_goal.pt [--samples 128]

Calibration frames are the training-demo calibration split (calib/observations_training_v1),
``--samples`` of them chosen evenly (the reference uses 128 samples). The artifact has the
evaluation format (embodiq/quant-artifact/1) and binds like any other AWQ artifact.

Next to ``--out`` a sidecar ``<out>.json`` records the artifact's sha256 and identity, so
a controller without torch can check it. ``identity`` hashes everything that decides the
result: checkpoint files, calibration manifests, producer code and arguments. With
``--cache DIR`` an artifact with the same identity is copied instead of regenerated
(about 15 minutes per suite); a rerun with an existing matching ``--out`` is a no-op.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCER_FILES = ("tools/generate_awq_reference.py", "src/embodiq/quant/awq_official.py",
                  "src/embodiq/quant/awq_blocks.py", "src/embodiq/quant/calibration.py",
                  "src/embodiq/quant/pack.py", "src/embodiq/quant/walker.py")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sidecar(out: Path) -> Path:
    return out.with_name(out.name + ".json")


def matches(out: Path, identity: str) -> bool:
    meta = sidecar(out)
    if not (out.is_file() and meta.is_file()):
        return False
    m = json.loads(meta.read_text())
    return m.get("identity") == identity and m.get("artifact_sha256") == sha_file(out)


def publish(src: Path, out: Path, meta: dict) -> None:
    """Copy src to out and write its sidecar, each atomically (artifact first)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, out)
    tmp = sidecar(out).with_name(f".{sidecar(out).name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, sidecar(out))


def compute_identity(args, manifests) -> tuple[str, str, str, str]:
    """(identity, checkpoint hash, calibration hash, producer code hash) for these arguments."""
    files = [args.checkpoint] if args.checkpoint.is_file() else sorted(p for p in args.checkpoint.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"no checkpoint files under {args.checkpoint}")
    ckpt_hash = hashlib.sha256(json.dumps({(p.name if p == args.checkpoint else str(p.relative_to(args.checkpoint))): sha_file(p)
                                           for p in files}, sort_keys=True).encode()).hexdigest()
    cal_hash = hashlib.sha256("".join(sha_file(p) for p in manifests).encode()).hexdigest()
    code_hash = hashlib.sha256("".join(sha_file(ROOT / f) for f in PRODUCER_FILES).encode()).hexdigest()
    identity = hashlib.sha256(json.dumps({
        "model": args.model, "suite": args.suite, "checkpoint": ckpt_hash, "calibration": cal_hash,
        "code": code_hash, "samples": args.samples, "clip_rows": args.clip_rows,
        "dataset_stats": sha_file(args.dataset_stats) if getattr(args, "dataset_stats", None) else None,
        "scopes": sorted(x.strip() for x in args.scopes.split(",") if x.strip())}, sort_keys=True).encode()).hexdigest()
    return identity, ckpt_hash, cal_hash, code_hash


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="vla_adapter", choices=("vla_adapter", "openvla", "fastwam"))
    ap.add_argument("--suite", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--dataset-stats", type=Path, help="FastWAM action normalization statistics")
    ap.add_argument("--observations", type=Path, default=ROOT / "calib/observations_training_v1")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--clip-rows", type=int, default=1024, help="input rows per layer for clipping (>= 512)")
    ap.add_argument("--scopes", default=None, help="default: the model's formal scope")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="reuse/store artifacts by identity under this directory")
    args = ap.parse_args(argv)
    if args.scopes is None:
        args.scopes = {"vla_adapter": "llm,vision_dino,vision_siglip,projector,action_head", "openvla": "llm",
                       "fastwam": "video_dit,action_dit"}[args.model]
    if (args.model == "fastwam") != (args.dataset_stats is not None):
        ap.error("--dataset-stats is required for, and only for, --model fastwam")
    if args.clip_rows < 512:
        ap.error("--clip-rows must be >= 512 (reference n_sample_token)")
    manifests = [args.observations / args.suite / f"task{t}" / "manifest.json" for t in range(10)]
    identity, ckpt_hash, cal_hash, code_hash = compute_identity(args, manifests)
    if args.out.exists() or sidecar(args.out).exists():
        if matches(args.out, identity):
            print(f"{args.out} is up to date (identity {identity[:12]})", flush=True)
            return 0
        ap.error(f"{args.out} exists with a different identity")
    cached = args.cache / args.model / args.suite / f"{identity}.pt" if args.cache else None
    if cached is not None and matches(cached, identity):
        publish(cached, args.out, json.loads(sidecar(cached).read_text()))
        print(f"reused {cached} (identity {identity[:12]})", flush=True)
        return 0
    sys.path[:0] = [str(ROOT / "src"), str(args.repo_root.resolve())]
    import numpy as np
    import torch
    from embodiq.backends.compat import tf_cpu_guard
    tf_cpu_guard.apply()
    from embodiq.core.rollout import build_observation
    from embodiq.quant.artifact import FORMAT, tensor_sha256
    from embodiq.quant.awq_official import (GROUPS, IMPLEMENTATION, CallCapture, clip_allowed, clip_for,
                                            inspect_module, resolve, search_group_scale)
    from embodiq.quant.calibration import ActivationCollector
    from embodiq.quant.spec import QuantSpec
    from embodiq.quant.walker import plan_quantization

    rows = []
    for mp in manifests:
        m = json.loads(mp.read_text())
        rows += [(mp, m, o) for o in m["observations"] if o["split"] == "calibration"]
    pick = sorted({int(i) for i in np.linspace(0, len(rows) - 1, min(args.samples, len(rows)))})
    rows = [rows[i] for i in pick]

    t0 = time.time()
    if args.model == "openvla":
        from embodiq.backends.openvla.policy import OpenVLAPolicy
        policy = OpenVLAPolicy(str(args.checkpoint), args.suite, device_index=0)
    elif args.model == "fastwam":
        from embodiq.backends.fastwam.policy import FastWAMPolicy
        policy = FastWAMPolicy(str(args.checkpoint), args.suite, repo_root=str(args.repo_root),
                               dataset_stats=str(args.dataset_stats), device_index=0)
    else:
        from embodiq.backends.adapter.policy import VLAAdapterPolicy
        policy = VLAAdapterPolicy(str(args.checkpoint), args.suite, device_index=0)
    policy.load()
    try:
        roots = policy.quantization_roots()
        spec = QuantSpec(method="awq", w_bit=4, group_size=128)
        scopes = {x.strip() for x in args.scopes.split(",") if x.strip()}
        report = plan_quantization(roots, args.model, spec, enabled_scopes=scopes)
        int4 = [r.name for r in report.layers if r.decision == "int4"]
        groups, unscaled = GROUPS[args.model](int4)
        linears = {n: resolve(roots, n) for n in int4}
        inspect = {g.inspect: resolve(roots, g.inspect) for g in groups}
        print(f"{len(int4)} int4 layers, {len(groups)} groups, unscaled {len(unscaled)}; "
              f"capturing {len(rows)} frames for {len(inspect)} inspected modules", flush=True)
        rows_per_call = max(8, -(-args.clip_rows // len(rows)))
        with CallCapture(inspect) as cap, ActivationCollector(linears, max_rows=args.clip_rows,
                                                               rows_per_call=rows_per_call, seed=42) as col:
            prefill_only = None
            if args.model == "openvla":
                # decoding the action tokens one at a time: replay only the prefill call of each step
                def gate(module, a, kw):
                    x = kw.get("inputs_embeds") if kw.get("inputs_embeds") is not None else kw.get("input_ids")
                    if x is None and a:
                        x = a[0]
                    cap.enabled = x is not None and x.shape[1] > 1
                prefill_only = resolve(roots, "language_model.model").register_forward_pre_hook(
                    gate, with_kwargs=True)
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
            if prefill_only is not None:
                prefill_only.remove()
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
            members = [linears[n] for n in g.linears]
            best = search_group_scale(inspect_module(g, inspect[g.inspect], members), members, calls[g.inspect],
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
        payload = {
            "format": FORMAT, "method": "awq", "implementation": IMPLEMENTATION, "implementation_version": "1",
            "producer_code_sha256": sha_file(Path(__file__)), "model_family": args.model, "suite": args.suite,
            "w_bit": 4, "group_size": 128, "source_checkpoint_sha256": ckpt_hash, "identity": identity,
            "calibration": {"manifest_sha256": cal_hash, "n_calibration": len(rows), "n_development": 0,
                            "source": str(args.observations), "selection": "evenly spaced over the calibration split"},
            "scope": sorted(scopes), "layers": layers, "created": time.strftime("%FT%T%z"), "formal": True,
            "validation_only": False,
            "unobserved_layers": sorted(set(unscaled)),
            "reference": {"algorithm": "mit-han-lab/llm-awq auto_scale + auto_clip", "groups": chosen,
                          "clipped_layers": clipped, "scale_application": "runtime 1/s per linear (equivalent to folding)"},
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.build")  # not publish()'s temp name
        torch.save(payload, tmp)
        meta = {"identity": identity, "artifact_sha256": sha_file(tmp), "method": "awq",
                "implementation": IMPLEMENTATION, "model_family": args.model, "suite": args.suite,
                "source_checkpoint_sha256": ckpt_hash, "calibration_manifest_sha256": cal_hash,
                "producer_code_sha256": code_hash, "created": payload["created"]}
        try:
            if cached is not None:
                publish(tmp, cached, meta)
            publish(tmp, args.out, meta)
        finally:
            tmp.unlink(missing_ok=True)
        rtn_groups = sum(1 for v in chosen.values() if v["ratio"] == 0)
        print(f"wrote {args.out}: {len(layers)} layers, {len(chosen)} groups ({rtn_groups} chose ratio 0), "
              f"{clipped} clipped, {time.time() - t0:.0f}s total", flush=True)
    finally:
        policy.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
