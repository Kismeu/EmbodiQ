"""Deployment rating v0: per entry (model x compression config x hardware), stars on three dimensions.

Modelled on vehicle safety ratings: each dimension is scored on its own, a gate decides
whether an entry may be recommended for deployment at all, and the overall rating may
not hide a weak dimension behind strong ones.

- Reliability: four-suite mean success on the frozen LIBERO baseline. A compressed
  entry must also be non-inferior to its own FP16: the 95% lower bound of the paired
  difference must stay above ``-NONINFERIORITY_MARGIN_PTS``.
- Robustness: scene robustness score (mean retention over the LIBERO-plus perturbation
  categories). A compressed entry loses a star when it is materially and significantly
  less robust than its FP16 (95% interval of ΔSRS entirely below ``-SRS_PENALTY``).
- Efficiency, per hardware profile: control latency per action and steady GPU memory.
  Entries are compared only within one profile.

Every threshold below is part of the rating version; changing one makes a new version.
Ratings near a threshold carry a "boundary" flag when the confidence interval spans it.
"""
from __future__ import annotations

import math

VERSION = "embodiq-rating/v0"

# stars: the first threshold met, from 5 stars down; below all of them is 1 star
RELIABILITY_PCT = (95.0, 90.0, 80.0, 65.0)          # four-suite mean success
ROBUSTNESS_SRS = (0.80, 0.70, 0.60, 0.50)          # mean retention under perturbation
LATENCY_MS = (10.0, 20.0, 50.0, 100.0)             # per action, lower is better
MEMORY_GIB = (4.0, 8.0, 16.0, 24.0)                # steady GPU memory, lower is better
NONINFERIORITY_MARGIN_PTS = 3.0
NONINFERIORITY_CAP = 3                              # reliability stars at most, when not non-inferior
SRS_PENALTY = 0.025
WEIGHTS = {"reliability": 0.5, "robustness": 0.3, "efficiency": 0.2}
GATE_MIN_RELIABILITY = 3
Z95 = 1.959963984540054


def stars_higher_better(value: float, thresholds) -> int:
    return next((5 - i for i, t in enumerate(thresholds) if value >= t), 1)


def stars_lower_better(value: float, thresholds) -> int:
    return next((5 - i for i, t in enumerate(thresholds) if value <= t), 1)


def spans_threshold(lo: float, hi: float, thresholds) -> bool:
    return any(lo < t <= hi for t in thresholds)


def paired_macro_delta(base_row: dict, row: dict) -> dict:
    """Four-suite mean of the per-suite paired differences, with its normal 95% interval.

    Per suite the variance of a paired difference of proportions is
    (b + c - (b - c)^2 / n) / n^2 with b, c the discordant counts; suites are independent.
    """
    # Sequential accumulation preserves the frozen v1 result across Python versions.
    delta_sum = var = 0.0
    for suite, c in row["suites"].items():
        base = {(t, e): s for t, e, s, *_ in base_row["suites"][suite]["episodes"]}
        pairs = [(base[(t, e)], s) for t, e, s, *_ in c["episodes"]]
        n = len(pairs)
        b = sum(1 for x, y in pairs if x and not y)
        c_ = sum(1 for x, y in pairs if y and not x)
        delta_sum += (c_ - b) / n
        var += (b + c_ - (b - c_) ** 2 / n) / n ** 2
    k = len(row["suites"])
    delta, se = delta_sum / k, math.sqrt(var) / k
    return {"delta_pts": 100 * delta, "ci95_pts": [100 * (delta - Z95 * se), 100 * (delta + Z95 * se)]}


def reliability(row: dict, base_row: dict | None) -> dict:
    if set(row["suites"]) != {"libero_spatial", "libero_object", "libero_goal", "libero_10"}:
        return {"stars": None, "reason": "needs all four suites"}
    n = sum(c["n_episodes"] for c in row["suites"].values())
    mean = 100 * row["four_suite_mean"]
    # interval of the mean of four independent suite rates (Wald on each, adequate at n=500)
    se = math.sqrt(sum(c["success_rate"] * (1 - c["success_rate"]) / c["n_episodes"]
                       for c in row["suites"].values())) / 4
    ci = [mean - 100 * Z95 * se, mean + 100 * Z95 * se]
    out = {"mean_pct": mean, "ci95_pct": ci, "n_episodes": n,
           "stars": stars_higher_better(mean, RELIABILITY_PCT),
           "boundary": spans_threshold(*ci, RELIABILITY_PCT)}
    if base_row is not None and row is not base_row:
        test = paired_macro_delta(base_row, row)
        ok = test["ci95_pts"][0] > -NONINFERIORITY_MARGIN_PTS
        out["vs_fp16"] = {**test, "noninferior": ok, "margin_pts": NONINFERIORITY_MARGIN_PTS}
        if not ok and out["stars"] > NONINFERIORITY_CAP:
            out["stars"], out["capped"] = NONINFERIORITY_CAP, "not non-inferior to FP16"
    return out


def robustness(entry: dict | None) -> dict:
    if entry is None or "srs" not in entry:
        return {"stars": None, "reason": "not measured"}
    out = {"srs": entry["srs"], "stars": stars_higher_better(entry["srs"], ROBUSTNESS_SRS),
           "weakest": min(entry["retention"], key=entry["retention"].get)}
    if "delta_srs_ci95" in entry:
        lo, hi = entry["delta_srs_ci95"]
        out["vs_fp16"] = {"delta_srs": entry["delta_srs"], "ci95": [lo, hi]}
        if hi < -SRS_PENALTY and out["stars"] > 1:
            out["stars"] -= 1
            out["penalty"] = f"less robust than FP16 (ΔSRS 95% interval below -{SRS_PENALTY})"
    return out


def efficiency(entry: dict | None) -> dict:
    if entry is None or entry.get("per_action_ms") is None or entry.get("steady_nvml_gib") is None:
        return {"stars": None, "reason": "not measured on this profile"}
    lat = stars_lower_better(entry["per_action_ms"], LATENCY_MS)
    mem = stars_lower_better(entry["steady_nvml_gib"], MEMORY_GIB)
    return {"per_action_ms": entry["per_action_ms"], "control_hz": 1000 / entry["per_action_ms"],
            "steady_gib": entry["steady_nvml_gib"],
            "energy_per_action_j": (entry.get("energy_per_action_mj") or 0) / 1000 or None,
            "latency_stars": lat, "memory_stars": mem, "stars": math.floor((lat + mem) / 2 + 0.5)}


def overall(dims: dict, compressed: bool) -> dict:
    rel = dims["reliability"]
    scored = {k: d["stars"] for k, d in dims.items() if d.get("stars") is not None}
    if rel.get("stars") is None:
        return {"stars": None, "deployable": None, "reason": "reliability not rated"}
    reasons = []
    if rel["stars"] < GATE_MIN_RELIABILITY:
        reasons.append(f"reliability below {GATE_MIN_RELIABILITY} stars")
    if compressed and not rel.get("vs_fp16", {}).get("noninferior", False):
        reasons.append("not non-inferior to FP16")
    w = {k: WEIGHTS[k] for k in scored}
    score = sum(w[k] * scored[k] for k in scored) / sum(w.values())
    stars = min(math.floor(score + 0.5), min(scored.values()) + 1)
    return {"stars": stars, "score": score, "deployable": not reasons, "gate_failures": reasons,
            "provisional": len(scored) < len(WEIGHTS), "missing": sorted(set(WEIGHTS) - set(scored))}


def rate(baseline: dict, robustness_reports: dict[str, dict]) -> dict:
    """Ratings for every row of a frozen baseline (embodiq/baseline/1 with an efficiency profile)."""
    eff = baseline.get("efficiency") or {}
    eff_rows = {(r["model"], r["method"], r["variant"]): r for r in eff.get("rows", [])}
    fp16 = {r["model"]: r for r in baseline["rows"] if r["method"] == "fp16"}
    entries = []
    for row in baseline["rows"]:
        key = (row["model"], row["method"], row["variant"])
        name = row["method"] + (f"@{row['variant']}" if row["variant"] else "")
        rob = (robustness_reports.get(row["model"]) or {}).get("methods", {}).get(name)
        dims = {"reliability": reliability(row, fp16.get(row["model"])),
                "robustness": robustness(rob), "efficiency": efficiency(eff_rows.get(key))}
        entries.append({"model": row["model"], "method": row["method"], "variant": row["variant"],
                        **dims, "overall": overall(dims, compressed=row["method"] != "fp16")})
    return {"schema": VERSION, "baseline": baseline["name"], "hardware_profile": eff.get("profile"),
            "hardware": eff.get("hardware"),
            "robustness": {m: r["manifest"] for m, r in robustness_reports.items()},
            "rules": {"reliability_pct": RELIABILITY_PCT, "robustness_srs": ROBUSTNESS_SRS,
                      "latency_ms_per_action": LATENCY_MS, "memory_gib": MEMORY_GIB,
                      "noninferiority_margin_pts": NONINFERIORITY_MARGIN_PTS,
                      "noninferiority_cap": NONINFERIORITY_CAP, "srs_penalty": SRS_PENALTY,
                      "weights": WEIGHTS, "gate_min_reliability": GATE_MIN_RELIABILITY,
                      "overall_cap": "at most the weakest rated dimension + 1"},
            "entries": entries}
