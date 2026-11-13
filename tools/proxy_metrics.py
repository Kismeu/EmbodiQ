"""Do cheap offline metrics predict the closed-loop loss of a compressed model?

    python tools/proxy_metrics.py --baseline baselines/libero_quant_v1/baseline.json \
        --report <run>/report/report.json [--out <dir>]

Closed-loop evaluation is expensive (an OpenVLA configuration takes a GPU-day); the
fixed-input comparison against FP16 (action error, gripper agreement) takes minutes.
For every compressed cell (model x method x suite) this pairs the offline metrics of
the run's report with the paired closed-loop difference of the frozen baseline, and
reports rank correlations overall and within each model (error scales differ between
models, so the within-model ranking is the question that matters for screening).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    syy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sxx * syy) if sxx and syy else None


def permutation_p(x, y, rho, n=5000, seed=0):
    """Two-sided p of a Spearman rho by permutation (exact enough at these sizes)."""
    import random
    rng = random.Random(seed)
    y = list(y)
    hits = 0
    for _ in range(n):
        rng.shuffle(y)
        r = spearman(x, y)
        hits += r is not None and abs(r) >= abs(rho) - 1e-12
    return (hits + 1) / (n + 1)


def pairs(baseline: dict, report: dict) -> list[dict]:
    rows = {(r["model"], r["method"]): r for r in baseline["rows"] if not r["variant"] or r["method"] == "rtn_mixed"}
    out = []
    for c in report["cells"]:
        if c["method"] == "fp16" or c.get("action_mean_abs_err") is None:
            continue
        row = rows.get((c["model"], c["method"]))
        cell = (row or {}).get("suites", {}).get(c["suite"])
        if not cell or "vs_fp16" not in cell:
            continue
        out.append({"model": c["model"], "method": c["method"], "suite": c["suite"],
                    "mae": c["action_mean_abs_err"], "gripper_disagreement": 1 - c["gripper_agreement"],
                    "cos_distance": 1 - c["action_mean_cos"] if c.get("action_mean_cos") is not None else None,
                    "delta_pts": cell["vs_fp16"]["delta_pts"], "p_value": cell["vs_fp16"]["p_value"]})
    return out


def analyse(points: list[dict]) -> dict:
    metrics = ("mae", "gripper_disagreement", "cos_distance")
    out = {"n_cells": len(points), "overall": {}, "within_model": {}}
    loss = [-p["delta_pts"] for p in points]           # larger = worse closed loop
    for m in metrics:
        xs = [p[m] for p in points]
        if None in xs:
            continue
        rho = spearman(xs, loss)
        out["overall"][m] = {"rho": rho, "p": permutation_p(xs, loss, rho) if rho is not None else None}
    for model in sorted({p["model"] for p in points}):
        sub = [p for p in points if p["model"] == model]
        loss_m = [-p["delta_pts"] for p in sub]
        out["within_model"][model] = {}
        for m in metrics:
            xs = [p[m] for p in sub]
            if None in xs:
                continue
            rho = spearman(xs, loss_m)
            out["within_model"][model][m] = {"rho": rho, "n": len(sub),
                                             "p": permutation_p(xs, loss_m, rho) if rho is not None else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True, help="pipeline report.json with fidelity columns")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    points = pairs(json.loads(args.baseline.read_text()), json.loads(args.report.read_text()))
    doc = {"points": points, **analyse(points)}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "proxy_metrics.json").write_text(json.dumps(doc, indent=1) + "\n")
    fmt = lambda r: "–" if r is None or r["rho"] is None else f"{r['rho']:+.2f} (p={r['p']:.2g})"  # noqa: E731
    print(f"{doc['n_cells']} compressed cells; Spearman rho of offline metric vs closed-loop loss")
    print("overall:", {m: fmt(r) for m, r in doc["overall"].items()})
    for model, rs in doc["within_model"].items():
        print(f"{model}:", {m: fmt(r) for m, r in rs.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
