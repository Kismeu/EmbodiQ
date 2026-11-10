"""Scene robustness from LIBERO-plus results: per-category rates, retention against clean LIBERO, paired deltas.

    python tools/report_robustness.py --manifest configs/benchmarks/liberoplus_subset_v1.json \
        --model vla_adapter --run fp16=<out dir> --run rtn=<out dir> \
        --baseline baselines/libero_quant_v1/baseline.json --out <dir>

Each ``--run`` is an evaluator output directory (``--benchmark liberoplus``) of one
method on the subset. Rates are post-stratified with the manifest's weights, so they
estimate the whole LIBERO-plus benchmark, not the equal-per-stratum subset.

- retention R_c = rate on category c / clean rate (the frozen baseline's four-suite
  mean for the same model and method, on unperturbed LIBERO);
- scene robustness score SRS = mean of R_c over the seven categories;
- against FP16: per category the paired success difference on the same perturbed
  tasks (McNemar exact p), and ΔSRS with a stratified paired bootstrap 95% interval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodiq.benchmarks.liberoplus import PROTOCOL, load_manifest  # noqa: E402
from embodiq.core.protocol import mcnemar_delta  # noqa: E402

CATEGORIES = ("Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
              "Background Textures", "Sensor Noise", "Objects Layout")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
BOOTSTRAP = 2000


def outcomes(manifest: dict, out_dir, suites=SUITES) -> dict:
    """(suite, task_id) -> success for one method, from one evaluator output directory or a list
    of them (one per suite); refuses results of another manifest or protocol."""
    got = {}
    dirs = [out_dir] if isinstance(out_dir, (str, Path)) else out_dir
    for path in sorted(p for d in dirs for p in Path(d).glob("*/*_results.json")):
        d = json.loads(path.read_text())
        if d["protocol"]["name"] != PROTOCOL:
            raise ValueError(f"{path}: protocol {d['protocol']['name']}, expected {PROTOCOL}")
        for e in d["episodes"]:
            meta = (e.get("aux") or {}).get("liberoplus") or {}
            if meta.get("manifest_sha256") != manifest["sha256"]:
                raise ValueError(f"{path}: results of another subset manifest")
            if e["status"] in ("env_error", "invalid"):
                raise ValueError(f"{path}: episode {e['episode_idx']} is {e['status']}; rerun it")
            got[(d["task_suite"], d["task_id"])] = e["status"] == "success"
    missing = [(t["suite"], t["task_id"]) for t in manifest["tasks"]
               if t["suite"] in suites and (t["suite"], t["task_id"]) not in got]
    if missing:
        raise ValueError(f"{out_dir}: {len(missing)} subset tasks have no result (e.g. {missing[:3]})")
    return got


def rate(tasks: list[dict], success: dict) -> float:
    w = sum(t["weight"] for t in tasks)
    return sum(t["weight"] * success[(t["suite"], t["task_id"])] for t in tasks) / w


def scores(tasks: list[dict], success: dict, clean: float | None) -> dict:
    by_cat = {c: [t for t in tasks if t["category"] == c] for c in CATEGORIES}
    rates = {c: rate(ts, success) for c, ts in by_cat.items() if ts}
    out = {"rate": rate(tasks, success), "by_category": rates}
    if clean:
        out["retention"] = {c: r / clean for c, r in rates.items()}
        out["srs"] = sum(out["retention"].values()) / len(out["retention"])
    return out


def bootstrap_delta_srs(tasks, a, b, clean_a, clean_b, seed=0) -> list[float]:
    """Resample tasks within each stratum (the same draw for both methods: paired)."""
    strata = {}
    for t in tasks:
        strata.setdefault(tuple(t["stratum"]), []).append(t)
    rng, deltas = random.Random(seed), []
    for _ in range(BOOTSTRAP):
        draw = [rng.choice(ts) for ts in strata.values() for _ in ts]
        deltas.append(scores(draw, b, clean_b)["srs"] - scores(draw, a, clean_a)["srs"])
    deltas.sort()
    return [deltas[int(0.025 * BOOTSTRAP)], deltas[int(0.975 * BOOTSTRAP) - 1]]


def clean_rate(baseline: dict | None, model: str, method: str, suites=SUITES) -> float | None:
    """Clean LIBERO rate over the same suites. ``method`` as the baseline names a row:
    ``rtn``, or ``rtn_mixed@0.02`` for a variant."""
    if baseline is None:
        return None
    name, _, variant = method.partition("@")
    row = next((r for r in baseline["rows"] if (r["model"], r["method"], r["variant"]) == (model, name, variant)), None)
    if row is None or any(s not in row["suites"] for s in suites):
        return None
    return sum(row["suites"][s]["success_rate"] for s in suites) / len(suites)


def report(manifest: dict, model: str, runs: dict, baseline: dict | None, suites=SUITES) -> dict:
    tasks = [t for t in manifest["tasks"] if t["suite"] in suites]
    results = {m: outcomes(manifest, d, suites) for m, d in runs.items()}
    doc = {"schema": "embodiq/robustness-report/1", "manifest": manifest["name"], "suites": list(suites),
           "manifest_sha256": manifest["sha256"], "model": model, "n_tasks": len(tasks),
           "baseline": baseline["name"] if baseline else None, "methods": {}}
    for method, success in results.items():
        clean = clean_rate(baseline, model, method, suites)
        entry = {"clean_rate": clean, **scores(tasks, success, clean)}
        if method != "fp16" and "fp16" in results:
            base = results["fp16"]
            entry["vs_fp16"] = {}
            for c in CATEGORIES:
                keys = [(t["suite"], t["task_id"]) for t in tasks if t["category"] == c]
                if not keys:
                    continue
                test = mcnemar_delta([(base[k], success[k]) for k in keys])
                entry["vs_fp16"][c] = {k: test[k] for k in ("n", "delta_pts", "p_value")}
            clean_fp16 = clean_rate(baseline, model, "fp16", suites)
            if clean and clean_fp16:
                entry["delta_srs"] = entry["srs"] - scores(tasks, base, clean_fp16)["srs"]
                entry["delta_srs_ci95"] = bootstrap_delta_srs(tasks, base, success, clean_fp16, clean)
        doc["methods"][method] = entry
    return doc


def markdown(doc: dict) -> str:
    methods = list(doc["methods"])
    lines = [f"# Scene robustness: {doc['model']} on {doc['manifest']} ({doc['n_tasks']} perturbed tasks)", "",
             "Rates are post-stratified to the whole LIBERO-plus benchmark. Retention R = rate / clean LIBERO rate. "
             "Δ: paired difference against FP16 on the subset's tasks (unweighted, McNemar exact p).", "",
             "| Category | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for c in [c for c in CATEGORIES if any(c in doc["methods"][m]["by_category"] for m in methods)]:
        cells = []
        for m in methods:
            e = doc["methods"][m]
            text = f"{100 * e['by_category'][c]:.1f}"
            if "retention" in e:
                text += f" (R {e['retention'][c]:.2f})"
            if "vs_fp16" in e:
                v = e["vs_fp16"][c]
                text += f"<br>Δ {v['delta_pts']:+.1f}, p={v['p_value']:.2g}"
            cells.append(text)
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("| **All** | " + " | ".join(f"{100 * doc['methods'][m]['rate']:.1f}" for m in methods) + " |")
    if all("srs" in doc["methods"][m] for m in methods):
        row = []
        for m in methods:
            e = doc["methods"][m]
            text = f"{e['srs']:.3f}"
            if "delta_srs" in e:
                lo, hi = e["delta_srs_ci95"]
                text += f"<br>ΔSRS {e['delta_srs']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            row.append(text)
        lines.append("| **SRS** | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", action="append", required=True,
                    help="method[@variant]=evaluator output directory (variant as in the baseline, e.g. rtn_mixed@0.02)")
    ap.add_argument("--baseline", type=Path, help="frozen baseline.json for the clean rates")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.run)
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    doc = report(load_manifest(args.manifest), args.model, runs, baseline)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "robustness.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    (args.out / "robustness.md").write_text(markdown(doc))
    print(markdown(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
