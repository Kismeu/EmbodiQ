"""Freeze a baseline: completed, integrity-checked pipeline cells into one versioned file.

    python tools/freeze_baseline.py configs/baselines/libero_quant_v1.json

The spec names, for every model / method / suite, the pipeline run whose result is
the baseline cell. Each run must pass its own report admission (the workbench's
``report``), and across cells the tool checks what makes them comparable: the same
protocol, seed and trial count, the same frozen initial state for every episode, and
the same checkpoint bytes for one model and suite under every method.

The output, ``baselines/<name>/baseline.json``, carries every episode outcome, so a
later submission can be paired episode by episode against the baseline without the
original run directories. ``baseline.md`` is the human-readable table.

Efficiency numbers are not frozen here: latency depends on the machine's load at
measurement time, so they come from one exclusive session per hardware profile.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodiq import pipeline as p  # noqa: E402
from embodiq.core.protocol import mcnemar_delta, wilson_ci95  # noqa: E402
from embodiq.pipeline_report import rollout_records  # noqa: E402

SCHEMA = "embodiq/baseline/1"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
METHOD_ORDER = {"fp16": 0, "rtn": 1, "rtn_mixed": 2, "awq": 3, "hsa": 4}


def parse_cell(key: str) -> tuple[str, str, str]:
    """``model/method`` or ``model/method@variant`` (variant as the workbench names it)."""
    model, _, rest = key.partition("/")
    method, _, variant = rest.partition("@")
    if not model or not method:
        raise ValueError(f"cell key must be model/method[@variant]: {key!r}")
    return model, method, variant


def checkpoint_identity(identity: dict, checkpoint: str) -> str:
    """One digest over every hashed file of a checkpoint (a directory or a single file)."""
    base = Path(checkpoint).resolve()
    files = sorted((str(Path(f).resolve().relative_to(base)) if Path(f).resolve() != base else ".", h)
                   for f, h in identity["files"].items()
                   if Path(f).resolve() == base or base in Path(f).resolve().parents)
    if not files:
        raise ValueError(f"checkpoint {checkpoint} has no hashed files in the run's input identity")
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def collect(workbench, run_id: str, model: str, method: str, variant: str, suite: str) -> dict:
    doc = workbench.report(run_id)   # raises unless the run's report passes its integrity check
    root = workbench.path(run_id)
    plan = p.read(root / "plan.json")
    if workbench._variant(plan, method) != variant:
        raise ValueError(f"{run_id}: {model}/{method} runs as variant "
                         f"{workbench._variant(plan, method)!r}, the spec says {variant!r}")
    cell = next((c for c in doc["cells"] if (c["model"], c["method"], c["suite"]) == (model, method, suite)), None)
    if cell is None:
        raise ValueError(f"{run_id} has no {model}/{method}/{suite} cell")
    job = next(j for j in plan["jobs"] if (j["model"], j["quant"], j["suite"]) == (model, method, suite))
    episodes, sources, quant = [], set(), None
    for path in rollout_records(root, job):
        d = p.read(path)
        source = (d["run"].get("git") or {}).get("embodiq_source_sha256")
        if source:
            sources.add(source)
        quant = quant or {k: d["quant"].get(k) for k in ("method", "w_bits", "group_size", "kernel", "spec_hash",
                                                         "implementation", "implementation_version")
                          if d["quant"].get(k) is not None}
        for e in d["episodes"]:
            episodes.append([d["task_id"], e["episode_idx"], e["status"] == "success", e.get("env_steps"),
                             (e.get("aux") or {}).get("initial_state_sha256")])
    episodes.sort()
    if len(episodes) != cell["n_episodes"] or sum(e[2] for e in episodes) != cell["n_success"]:
        raise ValueError(f"{run_id} {model}/{method}/{suite}: episodes do not add up to the report")
    return {"run_id": run_id, "plan_sha256": doc["plan_sha256"],
            "input_identity_sha256": doc["input_identity_sha256"],
            "report_sha256": p.digest(root / "report/report.json"),
            "protocol": job["protocol"], "seed": job["seed"], "trials": job["trials"],
            "checkpoint": job["checkpoint"],
            "checkpoint_sha256": checkpoint_identity(p.read(root / "input_identity.json"), job["checkpoint"]),
            "embodiq_source_sha256": sorted(sources), "quant": quant,
            "n_episodes": cell["n_episodes"], "n_success": cell["n_success"], "episodes": episodes}


def freeze(spec: dict, workbench) -> dict:
    cells = {}
    for key, suites in spec["cells"].items():
        model, method, variant = parse_cell(key)
        unknown = set(suites) - set(SUITES)
        if unknown:
            raise ValueError(f"{key}: unknown suites {sorted(unknown)}")
        for suite, run_id in suites.items():
            cells[(model, method, variant, suite)] = collect(workbench, run_id, model, method, variant, suite)

    # comparability across cells
    for field in ("protocol", "seed", "trials"):
        values = {c[field] for c in cells.values()}
        if len(values) != 1:
            raise ValueError(f"cells differ in {field}: {sorted(map(str, values))}")
    states, checkpoints = {}, {}
    for (model, method, variant, suite), c in cells.items():
        for task, ep, _, _, state in c["episodes"]:
            if state is None:
                raise ValueError(f"{model}/{method}/{suite} task {task} episode {ep} records no initial state")
            if states.setdefault((suite, task, ep), state) != state:
                raise ValueError(f"{suite} task {task} episode {ep}: initial states differ between cells")
        if checkpoints.setdefault((model, suite), c["checkpoint_sha256"]) != c["checkpoint_sha256"]:
            raise ValueError(f"{model}/{suite}: methods were evaluated on different checkpoint bytes")

    rows = {}
    for (model, method, variant, suite), c in sorted(cells.items()):
        lo, hi = wilson_ci95(c["n_success"], c["n_episodes"])
        c.update(success_rate=c["n_success"] / c["n_episodes"], wilson_ci95=[lo, hi])
        base = cells.get((model, "fp16", "", suite))
        if method != "fp16" and base is not None:
            a = {(t, e): s for t, e, s, _, _ in base["episodes"]}
            b = {(t, e): s for t, e, s, _, _ in c["episodes"]}
            keys = sorted(set(a) & set(b))
            test = mcnemar_delta([(a[k], b[k]) for k in keys])
            c["vs_fp16"] = {k: test[k] for k in ("n", "delta_pts", "n_baseline_only", "n_variant_only", "p_value")}
        row = rows.setdefault((model, method, variant), {"model": model, "method": method, "variant": variant,
                                                         "suites": {}})
        row["suites"][suite] = c
    out = []
    for row in sorted(rows.values(), key=lambda r: (r["model"], METHOD_ORDER.get(r["method"], 9), r["variant"])):
        got = row["suites"]
        if set(got) == set(SUITES):
            row["four_suite_mean"] = sum(c["success_rate"] for c in got.values()) / 4
            if all("vs_fp16" in c for c in got.values()):
                row["four_suite_delta_pts"] = sum(c["vs_fp16"]["delta_pts"] for c in got.values()) / 4
        out.append(row)
    any_cell = next(iter(cells.values()))
    doc = {"schema": SCHEMA, "name": spec["name"], "title": spec.get("title", ""),
            "frozen": time.strftime("%FT%T%z"), "benchmark": "libero",
            "protocol": any_cell["protocol"], "seed": any_cell["seed"], "trials_per_task": any_cell["trials"],
            "episode_fields": ["task_id", "episode_idx", "success", "env_steps", "initial_state_sha256"],
            "notes": spec.get("notes", []), "rows": out}
    if "efficiency" in spec:
        doc["efficiency"] = efficiency(spec["efficiency"], workbench, {(r["model"], r["method"], r["variant"]) for r in out})
    return doc


EFFICIENCY_FIELDS = ("query_ms", "per_action_ms", "query_p95_ms", "steady_nvml_gib", "energy_per_action_mj",
                     "mean_power_w", "bits_per_param_in_scope", "compression_in_scope", "action_mean_abs_err",
                     "gripper_agreement")


def efficiency(spec: dict, workbench, rows: set) -> dict:
    """One hardware profile's resource measurements: one validated run, one exclusive session.

    Latency depends on the machine's load when measured, so a profile comes from a single
    run's resource stages and is compared only with entries of the same profile.
    """
    run_id = spec["run"]
    doc = workbench.report(run_id)
    plan = p.read(workbench.path(run_id) / "plan.json")
    out = []
    for a in doc["aggregates"]:
        key = (a["model"], a["method"], workbench._variant(plan, a["method"]))
        if key not in rows:
            continue
        out.append({"model": key[0], "method": key[1], "variant": key[2],
                    **{k: a.get(k) for k in EFFICIENCY_FIELDS}})
    missing = rows - {(r["model"], r["method"], r["variant"]) for r in out}
    if missing:
        raise ValueError(f"efficiency run {run_id} has no resource measurement for {sorted(missing)}")
    return {"profile": spec["profile"], "hardware": spec.get("hardware", {}), "run_id": run_id,
            "report_sha256": p.digest(workbench.path(run_id) / "report/report.json"), "rows": out}


NAMES = {"fp16": "FP16", "rtn": "RTN W4", "rtn_mixed": "RTN W4 + sensitive bf16", "awq": "AWQ W4", "hsa": "HSA"}
SHORT = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "Long"}


def markdown(doc: dict) -> str:
    lines = [f"# {doc['title'] or doc['name']}", "",
             f"Frozen {doc['frozen'][:10]} · protocol `{doc['protocol']}` · seed {doc['seed']} · "
             f"{doc['trials_per_task']} trials × 10 tasks per suite.", "",
             "Success rate (Wilson 95% CI); Δ is paired against FP16 on the same initial states "
             "(McNemar exact p).", "",
             "| Model | Method | " + " | ".join(SHORT[s] for s in SUITES) + " | Mean | Δ vs FP16 |",
             "|---|---|" + "---|" * (len(SUITES) + 2)]
    for row in doc["rows"]:
        name = NAMES.get(row["method"], row["method"]) + (f" ({row['variant']})" if row["variant"] else "")
        cells = []
        for s in SUITES:
            c = row["suites"].get(s)
            if c is None:
                cells.append("–")
                continue
            text = f"{100 * c['success_rate']:.1f} ({100 * c['wilson_ci95'][0]:.1f}–{100 * c['wilson_ci95'][1]:.1f})"
            if "vs_fp16" in c:
                text += f"<br>Δ {c['vs_fp16']['delta_pts']:+.1f}, p={c['vs_fp16']['p_value']:.2g}"
            cells.append(text)
        mean = f"{100 * row['four_suite_mean']:.1f}" if "four_suite_mean" in row else "–"
        delta = f"{row['four_suite_delta_pts']:+.1f}" if "four_suite_delta_pts" in row else "–"
        lines.append(f"| {row['model']} | {name} | " + " | ".join(cells) + f" | {mean} | {delta} |")
    if doc["notes"]:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in doc["notes"]]
    lines += ["", "## Sources", "", "| Model | Method | Suite | Run | Report sha256 |", "|---|---|---|---|---|"]
    for row in doc["rows"]:
        for s, c in row["suites"].items():
            lines.append(f"| {row['model']} | {row['method']}{'@' + row['variant'] if row['variant'] else ''} "
                         f"| {s} | `{c['run_id']}` | `{c['report_sha256'][:12]}` |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--runs-root", type=Path, help="default: the spec's runs_root")
    ap.add_argument("--out", type=Path, help="default: baselines/<name>")
    args = ap.parse_args()
    from embodiq.web.server import Workbench
    spec = json.loads(args.spec.read_text())
    if spec.get("schema") != "embodiq/baseline-spec/1":
        raise SystemExit("not an embodiq/baseline-spec/1 file")
    workbench = Workbench(ROOT / "configs/stage_fp16_rtn.json", args.runs_root or spec["runs_root"])
    doc = freeze(spec, workbench)
    doc["spec_sha256"] = hashlib.sha256(args.spec.read_bytes()).hexdigest()
    out = args.out or ROOT / "baselines" / spec["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline.json").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
    (out / "baseline.md").write_text(markdown(doc))
    n = sum(len(r["suites"]) for r in doc["rows"])
    print(f"froze {n} cells into {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
