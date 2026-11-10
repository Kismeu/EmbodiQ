"""Deployment rating (embodiq.rating) of every entry of a frozen baseline.

    python tools/rate.py --baseline baselines/libero_quant_v1/baseline.json \
        --robustness vla_adapter=baselines/liberoplus_subset_v1/vla_adapter/robustness.json \
        --out baselines/libero_quant_v1/rating_v0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodiq import rating  # noqa: E402

NAMES = {"fp16": "FP16", "rtn": "RTN W4", "rtn_mixed": "RTN W4 + sensitive bf16", "awq": "AWQ W4", "hsa": "HSA"}


def stars(n) -> str:
    return "–" if n is None else "★" * n + "☆" * (5 - n)


def markdown(doc: dict) -> str:
    r = doc["rules"]
    lines = [f"# Deployment rating ({doc['schema']})", "",
             f"Baseline `{doc['baseline']}` · hardware profile `{doc['hardware_profile']}` · robustness: "
             + (", ".join(f"{m} on `{s}`" for m, s in doc["robustness"].items()) or "none"), "",
             "| Model | Config | Reliability | Robustness | Efficiency | Overall | Deployable |",
             "|---|---|---|---|---|---|---|"]
    for e in doc["entries"]:
        rel, rob, eff, ov = e["reliability"], e["robustness"], e["efficiency"], e["overall"]
        rel_text = f"{stars(rel['stars'])}<br>{rel['mean_pct']:.1f}%"
        if "vs_fp16" in rel:
            lo, hi = rel["vs_fp16"]["ci95_pts"]
            rel_text += f", Δ {rel['vs_fp16']['delta_pts']:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        rel_text += " (boundary)" if rel.get("boundary") else ""
        rob_text = stars(rob["stars"]) + (f"<br>SRS {rob['srs']:.3f}, weakest: {rob['weakest']}" if "srs" in rob else "<br>not measured")
        eff_text = stars(eff["stars"]) + (f"<br>{eff['per_action_ms']:.1f} ms/action, {eff['steady_gib']:.1f} GiB"
                                          if eff["stars"] else "")
        overall = stars(ov["stars"]) + (" (provisional)" if ov.get("provisional") else "")
        gate = "yes" if ov["deployable"] else "no: " + "; ".join(ov["gate_failures"])
        name = NAMES.get(e["method"], e["method"]) + (f" ({e['variant']})" if e["variant"] else "")
        lines.append(f"| {e['model']} | {name} | {rel_text} | {rob_text} | {eff_text} | {overall} | {gate} |")
    lines += ["", "## Rules", "",
              f"- Reliability: four-suite mean success ≥ {' / '.join(map(str, r['reliability_pct']))}% "
              f"for 5 / 4 / 3 / 2 stars. Compressed entries must be non-inferior to FP16 (paired 95% lower "
              f"bound > −{r['noninferiority_margin_pts']} pts), else at most {r['noninferiority_cap']} stars.",
              f"- Robustness: scene robustness score ≥ {' / '.join(map(str, r['robustness_srs']))}; one star "
              f"less when ΔSRS vs FP16 is entirely below −{r['srs_penalty']}.",
              f"- Efficiency ({doc['hardware_profile']}): mean of latency stars (≤ "
              f"{' / '.join(map(str, r['latency_ms_per_action']))} ms per action) and memory stars "
              f"(≤ {' / '.join(map(str, r['memory_gib']))} GiB).",
              f"- Overall: weighted {r['weights']}, at most the weakest rated dimension + 1; "
              "provisional when a dimension is not measured.",
              f"- Deployable: reliability ≥ {r['gate_min_reliability']} stars and, for compressed entries, "
              "non-inferior to FP16."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--robustness", action="append", default=[], help="model=robustness.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    baseline = json.loads(args.baseline.read_text())
    reports = {m: json.loads(Path(f).read_text()) for m, f in (x.split("=", 1) for x in args.robustness)}
    for model, rep in reports.items():
        if rep["model"] != model or rep.get("baseline") != baseline["name"]:
            raise SystemExit(f"{model}: robustness report is for {rep['model']} against {rep.get('baseline')}")
    doc = rating.rate(baseline, reports)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rating.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    (args.out / "rating.md").write_text(markdown(doc))
    print(markdown(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
