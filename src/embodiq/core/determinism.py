"""Deterministic CUDA execution for an evaluator process (opt-in: runtime.deterministic).

Closed loops amplify last-bit differences: one changed action component becomes a
different trajectory a few steps later. By default PyTorch may pick kernels whose
results depend on scheduling (atomics in reductions, non-deterministic algorithm
choices). ``enable()`` asks PyTorch for deterministic implementations only and raises
when an operation has none, instead of silently running a non-deterministic one.

It does not make results identical across GPU models, drivers or library versions;
those are recorded with every result.
"""
from __future__ import annotations

import os

WORKSPACE = ":4096:8"   # cuBLAS needs a fixed workspace for reproducible GEMMs


def enable() -> dict:
    """Switch this process to deterministic algorithms. Call before the model is loaded."""
    import torch

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (WORKSPACE, ":16:8"):
        if torch.cuda.is_initialized():
            raise RuntimeError("deterministic mode needs CUBLAS_WORKSPACE_CONFIG set before CUDA "
                               "is initialised (env/common.sh sets it)")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = WORKSPACE
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return state()


def state() -> dict:
    """What a result records about the mode it ran in."""
    import torch

    return {"deterministic": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
