import json

import pytest
import torch
from torch import nn

from embodiq.benchmarks import registry as benchmarks
from embodiq.core.diagnose import render_json, render_markdown, run_diagnosis
from embodiq.ctl.cli import main
from embodiq.quant import registry


def example():
    torch.manual_seed(34)
    model = nn.Sequential(nn.Linear(128, 128), nn.Linear(128, 128))
    x = torch.randn(32, 128)
    return dict(model=model, groups={"a": ["0"], "b": ["1"]}, calibration=x, inputs=x * 2,
                methods=["fp8"], drift_inputs={"stress": x * 10})


def test_registry_and_all_report_sections(monkeypatch):
    monkeypatch.setattr(registry, "METHODS", registry.METHODS.copy())
    monkeypatch.setattr(benchmarks, "BENCHMARKS", benchmarks.BENCHMARKS.copy())

    @registry.register_method("new", w_bit=8, format="fp8")
    def build(layer, spec, inputs):
        return registry.get_method("fp8").build(layer, spec, inputs)

    @benchmarks.register_benchmark("other")
    def episodes(scores):
        for i, score in enumerate(scores):
            yield "pick", 0, i, score > 0

    data = example()
    data.update(methods=["new"], benchmark="other",
                paired={"new": ([1, 1, 0], [0, 1, 1])},
                latency_cells={"new": dict(fp_fp=.75, q_fp=.5, fp_q=.5, q_q=.75)})
    report = run_diagnosis(**data)
    row = report["methods"]["new"]
    assert row["conformance"]["real"]["rel_l2"] > 0
    assert row["factorial"]["groups"] == ["a", "b"]
    assert row["drift"]["stress"]["0"]["clip_rate"] > 0
    assert row["latency"]["interaction"] == .5 and row["latency"]["ranking_reversal"]
    assert row["compare"]["n10"] == row["compare"]["n01"] == 1
    assert json.loads(render_json(report)) == report
    assert "n10=1" in render_markdown(report)


def test_cli_provider_json_and_markdown(tmp_path, capsys):
    cmd = ["diagnose", "--provider", __name__ + ":example", "--methods", "fp8"]
    out = tmp_path / "diag.json"
    assert main(cmd + ["--json", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)
    assert set(json.loads(out.read_text())["methods"]) == {"fp8"}
    assert main(cmd) == 0
    assert "Calibration drift" in capsys.readouterr().out


def test_measured_delays_are_not_scores():
    data = example()
    data["measure"] = lambda models, x: {"fp16": {"p50": 25}, "fp8": {"p50": 75}}
    report = run_diagnosis(**data)
    row = report["methods"]["fp8"]
    assert row["schedule"]["q_fp"]["steps"] == 1
    assert row["schedule"]["fp_q"]["steps"] == 2
    assert row["schedule"]["q_q"]["success_rate"] is None
    assert "Closed-loop scores pending" in render_markdown(report)
