"""Lightweight inference-time activation range probe."""
from __future__ import annotations

from collections.abc import Mapping

import torch


def _tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _range(bound):
    if isinstance(bound, Mapping):
        if "absmax" in bound:
            a = float(bound["absmax"])
            return -a, a, a
        lo, hi = float(bound["lo"]), float(bound["hi"])
        return lo, hi, max(abs(lo), abs(hi))
    if isinstance(bound, (tuple, list)):
        lo, hi = map(float, bound)
        return lo, hi, max(abs(lo), abs(hi))
    a = float(bound)
    return -a, a, a


class CalibDriftProbe:
    """Collect clip rate and range ratios for named modules during forward."""

    def __init__(self, model, calib_bounds):
        self.model = model
        self.calib_bounds = calib_bounds
        self.records = {}
        self.handles = []

    def __enter__(self):
        for name, module in self.model.named_modules():
            bound = self.calib_bounds.get(name, self.calib_bounds.get(module))
            if bound is not None:
                lo, hi, absmax = _range(bound)
                self.records[name] = {
                    "lo": lo, "hi": hi, "calib_absmax": absmax,
                    "calls": 0, "elements": 0, "clipped": 0,
                    "obs_absmax": 0.0, "p99_absmax": 0.0,
                }
                self.handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def _hook(self, name):
        def hook(module, inputs, output):
            row = self.records[name]
            for tensor in _tensors(output):
                values = tensor.detach().float().reshape(-1)
                if not values.numel():
                    continue
                row["calls"] += 1
                row["elements"] += values.numel()
                row["clipped"] += int(((values < row["lo"]) | (values > row["hi"])).sum())
                absolute = values.abs()
                row["obs_absmax"] = max(row["obs_absmax"], absolute.max().item())
                row["p99_absmax"] = max(row["p99_absmax"], torch.quantile(absolute, 0.99).item())
        return hook

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def summary(self, *, sort=False):
        rows = {}
        for name, row in self.records.items():
            total = row["elements"]
            scale = row["calib_absmax"]
            rows[name] = {
                "clip_rate": row["clipped"] / total if total else 0.0,
                "max_ratio": row["obs_absmax"] / scale if scale else float("inf"),
                "p99_ratio": row["p99_absmax"] / scale if scale else float("inf"),
                "calls": row["calls"],
                "elements": total,
            }
        if sort:
            return dict(sorted(rows.items(), key=lambda item: item[1]["clip_rate"], reverse=True))
        return rows

    def sorted_summary(self):
        return self.summary(sort=True)

    export = summary
