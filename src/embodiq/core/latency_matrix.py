"""2x2 numeric-versus-inference-delay decomposition."""
from __future__ import annotations

from collections.abc import Mapping

from embodiq.core.rollout import InferenceDelay


def _value(cell, metric=None):
    if isinstance(cell, Mapping):
        if "metrics" in cell:
            return _value(cell["metrics"], metric)
        if metric is not None:
            return float(cell[metric])
        for key in ("value", "score", "success_rate", "result"):
            if key in cell:
                return float(cell[key])
    return float(cell)


def summarize_latency_matrix(cells, *, metric=None):
    """Decompose cells fp_fp, q_fp, fp_q, q_q into four effects."""
    fp_fp = _value(cells["fp_fp"], metric)
    q_fp = _value(cells["q_fp"], metric)
    fp_q = _value(cells["fp_q"], metric)
    q_q = _value(cells["q_q"], metric)
    numeric = q_fp - fp_fp
    timing = fp_q - fp_fp
    net = q_q - fp_fp
    interaction = q_q - q_fp - fp_q + fp_fp
    q_at_fp = q_fp - fp_fp
    q_at_q = q_q - fp_q
    reversal = (q_at_fp < 0 < q_at_q) or (q_at_fp > 0 > q_at_q)
    return {
        "cells": dict(cells),
        "numeric_effect": numeric,
        "timing_effect": timing,
        "net_effect": net,
        "interaction": interaction,
        "numeric_effect_at_q_timing": q_at_q,
        "ranking_reversal": reversal,
        "sort_reversal": reversal,
    }


def plan_latency_matrix(fp_ms, q_ms, *, mode="blocking", control_hz=20.0):
    """Schedule four future rollouts without inferring scores from local timings."""
    delays = {key: InferenceDelay.from_ms(mode, ms, control_hz)
              for key, ms in (("fp", fp_ms), ("q", q_ms))}
    return {f"{policy}_{clock}": dict(policy=policy, delay_ms=d.ms, steps=d.steps,
                                      mode=d.mode, control_hz=d.control_hz, success_rate=None)
            for policy in delays for clock, d in delays.items()}


def execute_latency_matrix(runner, fp_strategy, q_strategy,
                           fp_delay=None, q_delay=None, *, metric=None):
    """Run the four closed-loop cells with runner(strategy, InferenceDelay)."""
    fp_delay = fp_delay or InferenceDelay()
    q_delay = q_delay or InferenceDelay()
    cells = {
        "fp_fp": runner(fp_strategy, fp_delay),
        "q_fp": runner(q_strategy, fp_delay),
        "fp_q": runner(fp_strategy, q_delay),
        "q_q": runner(q_strategy, q_delay),
    }
    result = summarize_latency_matrix(cells, metric=metric)
    result["delays"] = {"fp": fp_delay, "q": q_delay}
    return result


decompose_2x2 = summarize_latency_matrix
compute_effects = summarize_latency_matrix
latency_matrix = summarize_latency_matrix
run_latency_matrix = execute_latency_matrix
