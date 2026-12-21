"""Paired episode comparison for EmbodiQ and external JSONL runs."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Mapping

from embodiq.core.protocol import mcnemar_delta

Key = tuple[str, int, int]


def _outcome(row):
    for key in ("success", "succeeded", "is_success", "passed"):
        if key in row:
            return bool(row[key])
    if isinstance(row.get("result"), bool):
        return row["result"]
    status = row.get("status", row.get("outcome"))
    if status in {"success", "succeeded", "pass", "passed"}:
        return True
    if status in {"timeout", "failure", "failed", "error", "policy_error"}:
        return False
    return None


def _key(row, suite=None):
    suite = row.get("suite", row.get("task_suite", row.get("suite_name", suite)))
    task = row.get("task_id", row.get("task", row.get("task_index", 0)))
    episode = row.get("episode_idx", row.get("episode", row.get("trial", row.get("episode_id", 0))))
    return str(suite), int(task), int(episode)


def _match(meta, model, method, variant):
    policy = meta.get("policy", {})
    quant = meta.get("quant", {})
    got_model = meta.get("model", meta.get("model_family", policy.get("family")))
    got_method = meta.get("method", meta.get("quantization", quant.get("method")))
    got_variant = meta.get("variant", meta.get("config", quant.get("variant", "")))
    return ((model is None or got_model == model)
            and (method is None or got_method == method)
            and (variant is None or got_variant == variant))


def _put(out, key, value):
    if value is not None:
        out[key] = value


def _task_result_file(path, model, method, variant):
    data = json.loads(path.read_text())
    if not _match(data, model, method, variant):
        return {}
    suite, task = data["task_suite"], int(data["task_id"])
    out = {}
    for episode in data["episodes"]:
        row = episode if isinstance(episode, dict) else {
            "episode_idx": episode[0], "success": episode[1],
        }
        _put(out, (str(suite), task, int(row["episode_idx"])), _outcome(row))
    return out


def _baseline_row(data, model, method, variant):
    out = {}
    for row in data["rows"]:
        if not _match(row, model, method, variant):
            continue
        for suite, cell in row["suites"].items():
            for episode in cell["episodes"]:
                if isinstance(episode, dict):
                    _put(out, _key(episode, suite), _outcome(episode))
                else:
                    task, index, success = episode[:3]
                    _put(out, (str(suite), int(task), int(index)), bool(success))
    return out


def _jsonl(path, model, method, variant):
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if _match(row, model, method, variant):
                _put(out, _key(row), _outcome(row))
    return out


def load_episodes(source, *, model=None, method=None, variant=None) -> dict[Key, bool]:
    """Load episode outcomes from TaskResult, baseline JSON, or JSONL."""
    path = Path(source)
    if path.is_dir():
        out = {}
        for file in sorted(path.rglob("*_results.json")):
            out.update(_task_result_file(file, model, method, variant))
        return out
    if path.suffix == ".jsonl":
        return _jsonl(path, model, method, variant)
    data = json.loads(path.read_text())
    if "rows" in data:
        return _baseline_row(data, model, method, variant)
    if "episodes" in data and "task_suite" in data:
        return _task_result_file(path, model, method, variant)
    if isinstance(data, list):
        out = {}
        for row in data:
            if _match(row, model, method, variant):
                _put(out, _key(row), _outcome(row))
        return out
    return {}


def _counts(pairs):
    return {
        "n11": sum(b and v for b, v in pairs),
        "n10": sum(b and not v for b, v in pairs),
        "n01": sum((not b) and v for b, v in pairs),
        "n00": sum((not b) and (not v) for b, v in pairs),
    }


def compare_mappings(baseline: Mapping[Key, bool], variant: Mapping[Key, bool],
                     *, max_n10_rate=0.05):
    shared = sorted(set(baseline) & set(variant))
    pairs = [(bool(baseline[k]), bool(variant[k])) for k in shared]
    stat = mcnemar_delta(pairs)
    counts = _counts(pairs)
    n = len(pairs)
    delta = (counts["n01"] - counts["n10"]) / n if n else 0.0
    half = stat.get("half_width_95_pts", 0.0) / 100.0
    by_task = []
    grouped = defaultdict(list)
    for key, pair in zip(shared, pairs):
        grouped[key[:2]].append(pair)
    for (suite, task), rows in sorted(grouped.items()):
        task_counts = _counts(rows)
        task_n = len(rows)
        task_delta = (task_counts["n01"] - task_counts["n10"]) / task_n
        by_task.append({
            "suite": suite, "task_id": task, "n": task_n, **task_counts,
            "delta_sr": task_delta, "n10_rate": task_counts["n10"] / task_n,
        })
    max_rate = max((row["n10_rate"] for row in by_task), default=0.0)
    gate = "FAIL" if not n or max_rate > max_n10_rate else "WARN" if max_rate else "PASS"
    return {
        "n": n, **counts,
        "delta_sr": delta,
        "delta_ci95": [delta - half, delta + half],
        "n10_rate": counts["n10"] / n if n else 0.0,
        "p_value": stat.get("p_value", 1.0),
        "se": stat.get("se", 0.0),
        "n_dropped_unpaired": len(set(baseline) ^ set(variant)),
        "by_task": by_task,
        "max_n10_rate": max_rate,
        "gate": gate,
        "gate_limit": max_n10_rate,
    }


def compare_sources(baseline, variant, *, baseline_model=None, baseline_method=None,
                    baseline_variant=None, variant_model=None, variant_method=None,
                    variant_variant=None, max_n10_rate=0.05):
    left = load_episodes(baseline, model=baseline_model, method=baseline_method,
                         variant=baseline_variant)
    right = load_episodes(variant, model=variant_model, method=variant_method,
                          variant=variant_variant)
    result = compare_mappings(left, right, max_n10_rate=max_n10_rate)
    result["sources"] = {"baseline": str(baseline), "variant": str(variant)}
    return result


def render_markdown(result):
    lines = [
        "| suite | task | n | n11 | n10 | n01 | n00 | delta_sr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["by_task"]:
        lines.append("| {suite} | {task_id} | {n} | {n11} | {n10} | {n01} | {n00} | {delta_sr:.4f} |".format(**row))
    lines += [
        "",
        f"**overall** n={result['n']}  n11={result['n11']}  n10={result['n10']}  "
        f"n01={result['n01']}  n00={result['n00']}  n10_rate={result['n10_rate']:.4f}  "
        f"delta_sr={result['delta_sr']:.4f}  "
        f"p={result['p_value']:.4g}",
        f"**gate** {result['gate']}  max_n10_rate={result['max_n10_rate']:.4f} "
        f"limit={result['gate_limit']:.4f}",
    ]
    return "\n".join(lines)


paired_compare = compare_mappings
compare_runs = compare_sources
load_run = load_episodes
markdown = render_markdown
