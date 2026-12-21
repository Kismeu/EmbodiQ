import pytest
import torch
from torch import nn

from embodiq.quant.calib_probe import CalibDriftProbe


def test_probe_reports_clip_and_range_ratios():
    model = nn.Sequential(nn.Identity(), nn.Identity())
    x = torch.tensor([[-2.0, 0.0, .5, 2.0]])
    with CalibDriftProbe(model, {"0": (-1, 1), "1": {"absmax": 2}}) as probe:
        model(x)
        report = probe.summary(sort=True)
    assert list(report) == ["0", "1"]
    assert report["0"]["clip_rate"] == pytest.approx(.5)
    assert report["0"]["max_ratio"] == pytest.approx(2)
    assert report["0"]["p99_ratio"] > .9
    assert report["1"]["clip_rate"] == 0
    assert report["1"]["max_ratio"] == pytest.approx(1)


def test_export_is_compact_and_sorted():
    model = nn.Sequential(nn.Identity(), nn.Identity())
    with CalibDriftProbe(model, {"0": 1, "1": 1}) as probe:
        model(torch.tensor([[0.1, 2.0]]))
    assert set(probe.export()) == {"0", "1"}
    assert probe.sorted_summary()["0"]["clip_rate"] == probe.summary()["0"]["clip_rate"]
