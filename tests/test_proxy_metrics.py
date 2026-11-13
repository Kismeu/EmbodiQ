"""tools/proxy_metrics.py: rank correlation and pairing of offline metrics with closed-loop deltas."""
import importlib.util
from pytest import approx
from pathlib import Path

spec = importlib.util.spec_from_file_location("proxy_metrics", Path(__file__).resolve().parents[1] / "tools/proxy_metrics.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


def test_spearman_handles_ties_and_direction():
    assert pm.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == approx(1)
    assert pm.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == approx(-1)
    assert pm.ranks([5, 1, 5, 2]) == [3.5, 1, 3.5, 2]
    assert pm.spearman([1, 1, 1], [1, 2, 3]) is None and pm.spearman([1, 2], [1, 2]) is None


def test_pairs_take_offline_metrics_from_the_report_and_deltas_from_the_baseline():
    cell = lambda d: {"vs_fp16": {"delta_pts": d, "p_value": .5}}  # noqa: E731
    baseline = {"rows": [{"model": "m", "method": "rtn", "variant": "", "suites": {"s1": cell(-5), "s2": cell(-1)}},
                         {"model": "m", "method": "fp16", "variant": "", "suites": {"s1": {}, "s2": {}}}]}
    report = {"cells": [
        {"model": "m", "method": "rtn", "suite": "s1", "action_mean_abs_err": .3, "gripper_agreement": .9, "action_mean_cos": .8},
        {"model": "m", "method": "rtn", "suite": "s2", "action_mean_abs_err": .1, "gripper_agreement": 1, "action_mean_cos": .9},
        {"model": "m", "method": "fp16", "suite": "s1", "action_mean_abs_err": None}]}
    pts = pm.pairs(baseline, report)
    assert [(p["suite"], p["delta_pts"], p["mae"]) for p in pts] == [("s1", -5, .3), ("s2", -1, .1)]
    third = dict(pts[1], suite="s3", mae=.2, delta_pts=-3)
    out = pm.analyse(pts + [third])
    assert out["overall"]["mae"]["rho"] == approx(1) and out["within_model"]["m"]["mae"]["n"] == 3
