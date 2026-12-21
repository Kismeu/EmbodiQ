"""Small fixed-input numeric conformance and factorial replay helpers."""
from __future__ import annotations

from itertools import combinations
from math import inf

import torch


def _forward(model, inputs):
    if isinstance(inputs, dict):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)):
        return model(*inputs)
    return model(inputs)


def _tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, dict):
        return _tensor(next(iter(output.values())))
    if isinstance(output, (tuple, list)):
        return _tensor(output[0])
    return torch.as_tensor(output)


def _metrics(reference, candidate):
    ref = _tensor(reference).detach().float().reshape(-1)
    got = _tensor(candidate).detach().float().reshape(-1)
    diff = got - ref
    ref_norm = torch.linalg.vector_norm(ref).item()
    got_norm = torch.linalg.vector_norm(got).item()
    cos = torch.dot(ref, got).item() / (ref_norm * got_norm) if ref_norm and got_norm else 0.0
    diff_norm = torch.linalg.vector_norm(diff).item()
    return {
        "mae": diff.abs().mean().item(),
        "max_abs_err": diff.abs().max().item(),
        "rel_l2": diff_norm / ref_norm if ref_norm else (0.0 if diff_norm == 0 else inf),
        "cos_sim": cos,
    }


def kernel_conformance(model_fp, model_fake, model_real, inputs):
    """Compare fake quant and the real qlinear/triton_w4 path to FP output."""
    with torch.inference_mode():
        reference = _forward(model_fp, inputs)
        fake = _forward(model_fake, inputs)
        real = _forward(model_real, inputs)
    return {
        "fake": _metrics(reference, fake),
        "real": _metrics(reference, real),
        "real_vs_fake": _metrics(fake, real),
    }


def _label(active):
    return "+".join(active) if active else "fp"


def module_factorial_replay(build_model_fn, module_groups, inputs):
    """Replay every subset of groups and return errors, effects, and interactions.

    build_model_fn receives a tuple of active group names. Cell error is output
    MAE against the all-off FP cell, using one fixed input for every replay.
    """
    groups = tuple(module_groups)
    errors = {}
    cells = []
    with torch.inference_mode():
        reference = None
        for mask in range(1 << len(groups)):
            active = tuple(groups[i] for i in range(len(groups)) if mask & (1 << i))
            model = build_model_fn(active)
            output = _tensor(_forward(model, inputs)).detach().float()
            if reference is None:
                reference = output
            error = (output - reference).abs().mean().item()
            errors[mask] = error
            cells.append({"mask": mask, "groups": list(active), "error": error})
    main_effects = {}
    for bit, group in enumerate(groups):
        on = [errors[m] for m in errors if m & (1 << bit)]
        off = [errors[m] for m in errors if not m & (1 << bit)]
        main_effects[group] = sum(on) / len(on) - sum(off) / len(off)
    main_effects_at_fp = {
        group: errors[1 << bit] - errors[0]
        for bit, group in enumerate(groups)
    }
    interactions = {}
    interactions_at_fp = {}
    for a, b in combinations(range(len(groups)), 2):
        values = {}
        for aa, bb in ((0, 0), (1, 0), (0, 1), (1, 1)):
            rows = [
                errors[m] for m in errors
                if bool(m & (1 << a)) == bool(aa)
                and bool(m & (1 << b)) == bool(bb)
            ]
            values[aa, bb] = sum(rows) / len(rows)
        label = f"{groups[a]}:{groups[b]}"
        interactions[label] = values[1, 1] - values[1, 0] - values[0, 1] + values[0, 0]
        interactions_at_fp[label] = errors[(1 << a) | (1 << b)] - errors[1 << a] - errors[1 << b] + errors[0]
    non_monotonic = []
    details = []
    for mask, error in errors.items():
        if mask.bit_count() < 2:
            continue
        parents = [errors[mask ^ (1 << bit)] for bit in range(len(groups)) if mask & (1 << bit)]
        if any(error < parent for parent in parents):
            active = tuple(groups[i] for i in range(len(groups)) if mask & (1 << i))
            non_monotonic.append(_label(active))
            details.append({"groups": list(active), "error": error, "parents": parents})
    return {
        "groups": list(groups),
        "cells": cells,
        "errors": {_label(tuple(groups[i] for i in range(len(groups)) if mask & (1 << i))): value
                   for mask, value in errors.items()},
        "main_effects": main_effects,
        "main_effects_at_fp": main_effects_at_fp,
        "interactions": interactions,
        "interactions_at_fp": interactions_at_fp,
        "non_monotonic": non_monotonic,
        "non_monotonic_details": details,
    }
