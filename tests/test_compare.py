import json

from embodiq.core.compare import compare_mappings, load_episodes
from embodiq.ctl.cli import main


def result(path, family, method, values):
    path.write_text(json.dumps({
        "task_suite": "libero_spatial",
        "task_id": 0,
        "policy": {"family": family},
        "quant": {"method": method},
        "episodes": [
            {"episode_idx": i, "status": "success" if ok else "timeout"}
            for i, ok in enumerate(values)
        ],
    }))


def test_pair_counts_and_task_gate():
    baseline = {("s", 0, i): value for i, value in enumerate((True, True, False, False))}
    variant = {("s", 0, i): value for i, value in enumerate((True, False, True, False))}
    out = compare_mappings(baseline, variant, max_n10_rate=.5)
    assert {out[k] for k in ("n11", "n10", "n01", "n00")} == {1}
    assert out["delta_sr"] == 0
    assert out["gate"] == "WARN"
    assert out["by_task"][0]["n10_rate"] == .25


def test_task_result_and_jsonl_import(tmp_path):
    left = tmp_path / "left.json"
    right = tmp_path / "right.jsonl"
    result(left, "demo", "fp16", (True, False))
    right.write_text("\n".join(json.dumps({
        "suite": "libero_spatial", "task_id": 0, "episode_idx": i,
        "model": "demo", "method": "rtn", "success": ok,
    }) for i, ok in enumerate((False, False))) + "\n")
    assert load_episodes(left, model="demo", method="fp16") == {
        ("libero_spatial", 0, 0): True, ("libero_spatial", 0, 1): False}
    assert load_episodes(right, model="demo", method="rtn")[("libero_spatial", 0, 0)] is False


def test_baseline_rows_and_cli_json(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    variant = tmp_path / "variant.jsonl"
    baseline.write_text(json.dumps({"rows": [{
        "model": "demo", "method": "fp16", "variant": "",
        "suites": {"s": {"episodes": [[0, 0, True, 1, "x"], [0, 1, False, 1, "y"]]}},
    }]}))
    variant.write_text("\n".join(json.dumps({
        "suite": "s", "task_id": 0, "episode_idx": i,
        "model": "demo", "method": "rtn", "success": ok,
    }) for i, ok in enumerate((True, True))) + "\n")
    assert main(["compare", str(baseline), str(variant), "--baseline-model", "demo",
                 "--baseline-method", "fp16", "--variant-model", "demo",
                 "--variant-method", "rtn", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["n11"], out["n10"], out["n01"], out["n00"]) == (1, 0, 1, 0)
