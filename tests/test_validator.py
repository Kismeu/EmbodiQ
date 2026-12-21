import json

import pytest

from embodiq.core.compare import compare_sources
from embodiq.core.validator import validate_pair, validate_sources
from embodiq.ctl.cli import main

KEYS = [("s", 0, 0), ("s", 0, 1)]
META = dict(checkpoint_sha256="a", quantizer="rtn", scope=["vision"], format="W4",
            group_size=128, calibration_source="piper", kernel="triton")


def test_declared_pair_and_legacy_jsonl(tmp_path):
    check = validate_pair(META, META, KEYS, reversed(KEYS))
    assert check["status"] == "VALID" and not check["warnings"]
    assert check["checks"]["factors"]["variant"]["kernel"] == "triton"
    raw = tmp_path / "data.jsonl"
    raw.write_text('{"suite":"s","task_id":0,"episode_idx":0,"success":true}\n')
    result = compare_sources(raw, raw)
    assert result["gate"] == "PASS"
    assert result["validation"]["checks"]["checkpoint_sha256"] == "unknown"
    assert result["validation"]["warnings"]


@pytest.mark.parametrize("changes,reason", [
    (dict(checkpoint_sha256="other"), "checkpoint_sha256"),
    (dict(quant={"artifact": {"source_checkpoint_sha256": "other"}}), "checkpoint_sha256"),
    (dict(quant={"artifact": {"n_layers": 2}}, quant_report={"actual_layers": ["v"]}), "mismatch"),
    (dict(split={"calibration": [1, 2], "test": [2, 3]}), "split"),
    (dict(split={"selection": ["test"], "test": ["test"]}), "split"),
    (dict(quant_report={"layers": [{"name": "v", "decision": "bf16"}]}), "zero"),
    (dict(declared_layers=["v"], quant_report={"actual_layers": ["k"]}), "mismatch"),
])
def test_hard_failure(changes, reason):
    report = validate_pair(META, {**META, **changes}, KEYS, KEYS)
    assert report["status"] == "INVALID" and reason in report["errors"][0]


def test_missing_and_duplicate_keys():
    report = validate_pair({}, {}, KEYS, KEYS[:1])
    assert report["status"] == "INVALID" and report["unpaired_count"] == 1
    assert validate_pair({}, {}, KEYS, KEYS + KEYS)["status"] == "INVALID"
    assert validate_pair({}, {}, [("s", None, 1)], [("s", None, 1)])["status"] == "INVALID"
    row = dict(suite="s", task_id=0)
    assert validate_pair({}, {}, [row], [row])["status"] == "INVALID"


@pytest.mark.parametrize("outcome,limit", [(True, .05), (False, 1), (False, .05)])
def test_invalid_overrides_all_gates_and_cli(tmp_path, capsys, outcome, limit):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    row = dict(suite="s", task_id=0, episode_idx=0, success=True, meta=META)
    a.write_text(json.dumps(row))
    b.write_text(json.dumps(dict(row, success=outcome, meta=dict(META, checkpoint_sha256="b"))))
    result = compare_sources(a, b, max_n10_rate=limit)
    assert result["n"] == 1
    assert result["gate"] == result["validation"]["status"] == "INVALID"
    assert main(["validate", str(a), str(b), "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == result["validation"]


def test_frozen_hashes_must_match_by_suite(tmp_path):
    path = tmp_path / "baseline.json"

    def row(method, hashes):
        return {"method": method, "suites": {
            suite: {"checkpoint_sha256": sha, "episodes": [[1, 0, True]]}
            for suite, sha in zip(("a", "b"), hashes)}}

    for hashes, status in [("xy", "VALID"), ("yx", "INVALID")]:
        path.write_text(json.dumps({"rows": [row("fp16", "xy"), row("rtn", hashes)]}))
        r = validate_sources(path, path, baseline_method="fp16", variant_method="rtn")
        assert r["status"] == status


def test_task_result_and_native_quant_report(tmp_path):
    suite = tmp_path / "s"
    suite.mkdir()
    (suite / "task0_results.json").write_text(json.dumps({
        "task_suite": "s", "task_id": 0, "quant": {"method": "rtn", "w_bits": 4},
        "episodes": [[0, True]], "declared_layers": ["v"],
    }))
    q = tmp_path / "quant_reports" / "s_rtn.json"
    q.parent.mkdir()
    for name, status in [("v", "VALID"), ("k", "INVALID")]:
        q.write_text(json.dumps({"layers": [{"name": name, "decision": "int4"}]}))
        report = validate_sources(tmp_path, tmp_path)
        assert report["status"] == status
        assert report["checks"]["factors"]["variant"]["format"] == "W4"


def test_artifact_covers_int4_only_and_cross_run_split_isolation():
    artifact = dict(n_layers=1, source_checkpoint_sha256="a", w_bit=4, group_size=128,
                    method="awq", scope=["vision"], calibration={"manifest_sha256": "cal"})
    layers = [dict(name="q", decision="int4"), dict(name="down", decision="int8")]
    meta = dict(quant={"artifact": artifact, "kernel": "triton"}, quant_report={"layers": layers},
                split={"selection_ids": [4]})
    result = validate_pair(META, meta, KEYS, KEYS)
    assert result["status"] == "VALID" and not result["warnings"]
    result = validate_pair(dict(META, split={"test_ids": [4]}), meta, KEYS, KEYS)
    assert result["status"] == "INVALID" and result["checks"]["split_overlap"] == 1


def test_unpaired_jsonl_retains_shared_statistics(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    rows = [json.dumps(dict(suite="s", task_id=0, episode_idx=i, success=True)) for i in range(2)]
    a.write_text("\n".join(rows))
    b.write_text(rows[0])
    out = compare_sources(a, b)
    assert out["gate"] == "INVALID" and out["n11"] == 1
    assert out["validation"]["unpaired_count"] == out["n_dropped_unpaired"] == 1
