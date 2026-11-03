"""Which layers to keep in bf16: leave-one-unit-out sensitivity on held-out frames.

    python tools/layer_sensitivity.py --model vla_adapter --suite libero_goal --method rtn \
        --checkpoint <ckpt> --repo-root <repo> --budget 0.02 --out keep.json

Units are the groups of linears that share one input (embodiq.quant.awq_official), plus
any other int4 layer on its own. Starting from the fully quantized model (fake-quantized
in place with exactly the weights the int4 kernel would hold, swap.quantized_reference),
each unit in turn is put back to its original weights, and the drop in the mean absolute
action error against the unquantized model is its gain. Units are then taken greedily by
gain per parameter until ``--budget`` (fraction of the int4 parameters) is used, and the
error with the whole selection restored is measured.

Frames come from the development split of the calibration observations, skipping the
fixed inputs the resource benchmark scores fidelity on, so the selection is not judged on
the frames it was chosen on. The output (``keep_bf16`` plus the per-unit table) is read by
``--keep-bf16`` of the evaluator and the resource benchmark.

As a pipeline stage (``--cache``) it behaves like tools/generate_awq_reference.py: a sidecar
``<out>.json`` records the selection's sha256 and an identity over everything that decides
it (checkpoint, frames, excluded inputs, code, budget); an identical selection is copied
from the cache, and a rerun with a matching ``--out`` is a no-op.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCER_FILES = ("tools/layer_sensitivity.py", "src/embodiq/quant/awq_official.py", "src/embodiq/quant/swap.py",
                  "src/embodiq/quant/pack.py", "src/embodiq/quant/walker.py")


def cache_helpers():
    """sha_file / sidecar / matches / publish, shared with the AWQ generator (unchanged there)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("generate_awq_reference", ROOT / "tools/generate_awq_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_identity(args, files_hash, sha_file, *, with_budget=True) -> str:
    """Identity of a selection; without the budget, of the per-unit measurement it is chosen from."""
    ckpt = [args.checkpoint] if args.checkpoint.is_file() else sorted(p for p in args.checkpoint.rglob("*") if p.is_file())
    return hashlib.sha256(json.dumps({
        "model": args.model, "suite": args.suite, "method": args.method, "frames": args.frames,
        **({"budget": args.budget} if with_budget else {"measurement": True}),
        "checkpoint": {str(p.relative_to(args.checkpoint)) if p != args.checkpoint else p.name: sha_file(p) for p in ckpt},
        "artifact": sha_file(args.artifact) if args.artifact else None,
        "dataset_stats": sha_file(args.dataset_stats) if args.dataset_stats else None,
        "exclude_inputs": sha_file(args.exclude_inputs) if args.exclude_inputs.is_file() else None,
        "observations": files_hash,
        "code": [sha_file(ROOT / f) for f in PRODUCER_FILES]}, sort_keys=True).encode()).hexdigest()


def select(units, budget_params):
    """Greedy by gain per parameter; units with no gain are never taken."""
    chosen, used = [], 0
    for u in sorted(units, key=lambda u: u["gain"] / u["params"], reverse=True):
        if u["gain"] <= 0 or used + u["params"] > budget_params:
            continue
        chosen.append(u)
        used += u["params"]
    return chosen, used


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, choices=("vla_adapter", "openvla", "fastwam"))
    ap.add_argument("--suite", required=True)
    ap.add_argument("--method", default="rtn", choices=("rtn", "awq"))
    ap.add_argument("--artifact", type=Path, help="AWQ artifact (required for --method awq)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--dataset-stats", type=Path)
    ap.add_argument("--observations", type=Path, default=ROOT / "calib/observations_training_v1")
    ap.add_argument("--exclude-inputs", type=Path, default=ROOT / "results/resource_bench/inputs_v1.json",
                    help="fixed-input manifest whose frames are not used for selection")
    ap.add_argument("--frames", type=int, default=0, help="evenly spaced subset; default all remaining frames")
    ap.add_argument("--budget", type=float, default=0.02, help="fraction of int4 parameters kept in bf16")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="reuse/store selections by identity under this directory")
    ap.add_argument("--label", default="rtn_mixed", help="method name recorded in the sidecar")
    args = ap.parse_args(argv)
    if (args.method == "awq") != (args.artifact is not None):
        ap.error("--artifact is required for, and only for, --method awq")
    if not 0 < args.budget < 1:
        ap.error("--budget must be in (0, 1)")
    helpers = cache_helpers()
    manifests = [args.observations / args.suite / f"task{t}" / "manifest.json" for t in range(10)]
    files_hash = [helpers.sha_file(m) for m in manifests]
    identity = compute_identity(args, files_hash, helpers.sha_file)
    # the per-unit measurement does not depend on the budget: other budgets reuse it
    units_cache = (args.cache / args.model / args.suite /
                   f"units-{compute_identity(args, files_hash, helpers.sha_file, with_budget=False)}.json"
                   if args.cache else None)
    if args.out.exists() or helpers.sidecar(args.out).exists():
        if helpers.matches(args.out, identity):
            print(f"{args.out} is up to date (identity {identity[:12]})", flush=True)
            return 0
        ap.error(f"{args.out} exists with a different identity")
    cached = args.cache / args.model / args.suite / f"{identity}.json" if args.cache else None
    if cached is not None and helpers.matches(cached, identity):
        helpers.publish(cached, args.out, json.loads(helpers.sidecar(cached).read_text()))
        print(f"reused {cached} (identity {identity[:12]})", flush=True)
        return 0
    sys.path[:0] = [str(ROOT / "src"), str(args.repo_root.resolve())]
    import numpy as np
    import torch
    from embodiq.backends.compat import tf_cpu_guard
    tf_cpu_guard.apply()
    from embodiq.core.rollout import build_observation
    from embodiq.entry.run_adapter import MODEL_SCOPES
    from embodiq.quant.artifact import QuantArtifact
    from embodiq.quant.awq_official import GROUPS, resolve
    from embodiq.quant.spec import QuantSpec
    from embodiq.quant.swap import quantized_reference
    from embodiq.quant.walker import plan_quantization

    excluded = set()
    if args.exclude_inputs.is_file():
        doc = json.loads(args.exclude_inputs.read_text())
        excluded = {row["sha256"] for t in doc["tasks"] for row in t["observations"]}
    rows = []
    for task in range(10):
        mp = args.observations / args.suite / f"task{task}" / "manifest.json"
        m = json.loads(mp.read_text())
        rows += [(mp.parent / o["file"], o, m["instruction"]) for o in m["observations"]
                 if o["split"] == "development" and o["sha256"] not in excluded]
    if args.frames and args.frames < len(rows):
        rows = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, args.frames)]
    if not rows:
        raise ValueError("no development frames left after excluding the fixed inputs")
    obs = []
    for path, o, instruction in rows:
        if hashlib.sha256(path.read_bytes()).hexdigest() != o["sha256"]:
            raise ValueError(f"observation drift: {path}")
        with np.load(path, allow_pickle=False) as z:
            obs.append(build_observation({k: z[k] for k in z.files}, o["frame_id"], instruction))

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
    t0 = time.time()
    policy.load()
    try:
        roots = policy.quantization_roots()
        spec = QuantSpec(method=args.method)
        report = plan_quantization(roots, args.model, spec, enabled_scopes=set(MODEL_SCOPES[args.model]))
        int4 = [r.name for r in report.layers if r.decision == "int4"]
        layers = {n: resolve(roots, n) for n in int4}
        scales, clips = {}, {}
        if args.artifact is not None:
            bound = QuantArtifact.load(args.artifact).bind(roots, report, spec, args.model,
                                                           scopes=set(MODEL_SCOPES[args.model]))
            scales, clips = bound.input_scales, bound.clips
        groups, singles = GROUPS[args.model](int4) if args.model in GROUPS else ([], int4)
        units = [list(g.linears) for g in groups] + [[n] for n in singles]

        def actions():
            out = []
            for i, o in enumerate(obs):
                torch.manual_seed(i)  # FastWAM samples noise; identical draws across passes
                with torch.inference_mode():
                    out.append(np.asarray(policy.act(o).actions, dtype=np.float64))
            return np.stack(out)

        reference = actions()
        original = {n: layers[n].weight.detach().to("cpu", copy=True) for n in int4}
        quantized = {}
        with torch.no_grad():
            for n in int4:
                w = quantized_reference(layers[n].weight, scales.get(n), clips.get(n), spec.group_size)
                quantized[n] = w.to(layers[n].weight.dtype).cpu()
                layers[n].weight.copy_(quantized[n])

        def error():
            return float(np.abs(actions() - reference).mean())

        def restore(names, weights):
            with torch.no_grad():
                for n in names:
                    layers[n].weight.copy_(weights[n])

        full = error()
        print(f"{len(units)} units over {len(int4)} int4 layers; {len(obs)} frames; "
              f"fully quantized error {full:.5f} ({time.time() - t0:.0f}s)", flush=True)
        table = None
        if units_cache is not None and units_cache.is_file():
            saved = json.loads(units_cache.read_text())
            # the cached measurement must be of this very model state (the forward pass is deterministic)
            if abs(saved["error_fully_quantized"] - full) <= 1e-9 and len(saved["units"]) == len(units):
                table = saved["units"]
                print(f"reused per-unit measurement {units_cache.name[:18]} ({len(table)} units)", flush=True)
        if table is None:
            table = []
            for i, names in enumerate(units, 1):
                restore(names, original)
                err = error()
                restore(names, quantized)
                table.append({"layers": names, "params": sum(layers[n].weight.numel() for n in names),
                              "error": err, "gain": full - err})
                if i % 25 == 0:
                    print(f"  {i}/{len(units)} units ({time.time() - t0:.0f}s)", flush=True)
            if units_cache is not None:
                units_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = units_cache.with_name(f".{units_cache.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps({"error_fully_quantized": full, "units": table}))
                os.replace(tmp, units_cache)
        total = sum(layers[n].weight.numel() for n in int4)
        chosen, used = select(table, args.budget * total)
        keep = sorted(n for u in chosen for n in u["layers"])
        restore(keep, original)
        selected_error = error()
        restore(keep, quantized)
        doc = {"schema": "embodiq/layer-sensitivity/1", "model": args.model, "suite": args.suite,
               "method": args.method, "artifact": str(args.artifact) if args.artifact else None,
               "checkpoint": str(args.checkpoint), "frames": len(obs), "budget": args.budget,
               "int4_params": total, "kept_params": used, "kept_fraction": used / total,
               "error_fully_quantized": full, "error_with_selection": selected_error,
               "keep_bf16": keep, "units": sorted(table, key=lambda u: -u["gain"])}
        doc["identity"] = identity
        args.out.parent.mkdir(parents=True, exist_ok=True)
        build = args.out.with_name(f".{args.out.name}.{os.getpid()}.build")
        build.write_text(json.dumps(doc, indent=1))
        meta = {"identity": identity, "artifact_sha256": helpers.sha_file(build), "method": args.label,
                "model_family": args.model, "suite": args.suite, "budget": args.budget,
                "kept_layers": len(keep), "created": time.strftime("%FT%T%z")}
        try:
            if cached is not None:
                helpers.publish(build, cached, meta)
            helpers.publish(build, args.out, meta)
        finally:
            build.unlink(missing_ok=True)
        print(f"wrote {args.out}: keep {len(keep)} layers ({100 * used / total:.2f}% of int4 params); "
              f"error {full:.5f} -> {selected_error:.5f} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        policy.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
