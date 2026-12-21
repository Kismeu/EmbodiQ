"""Groupwise GPTQ in the same (code, scale, offset) layout as RTN."""
from __future__ import annotations

import torch

from embodiq.quant.pack import MAX_INT4, group_quantize_int4


@torch.no_grad()
def gptq_quantize(weight: torch.Tensor, inputs: torch.Tensor, group_size: int = 128,
                  damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] from calibration inputs [..., K] in input-channel order.

    Damping is relative to the mean diagonal of X.T @ X. The upper factor U
    satisfies U.T @ U = H^-1. Each row distributes one column's rounding error
    to the remaining columns, with updates outside the group batched as a GEMM.
    """
    n, k = weight.shape
    x = inputs.reshape(-1, k).to(weight.device, torch.float32)
    h = x.T @ x
    h.diagonal().add_(damp * h.diagonal().mean().clamp_min(1e-6))
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    u = torch.linalg.cholesky(inverse, upper=True)

    w = weight.to(torch.float32, copy=True)
    codes = torch.empty((k, n), device=w.device, dtype=torch.uint8)
    scales, zeros = [], []
    for start in range(0, k, group_size):
        end = start + group_size
        group = w[:, start:end]
        _, s, z = group_quantize_int4(group, group_size)
        scales.append(s)
        zeros.append(z)
        s, z = s[:, 0], z[:, 0]
        block = group.T.contiguous()
        errors = torch.empty_like(block)
        for i, col in enumerate(block):
            j = start + i
            q = ((col - z) / s).round_().add_(8).clamp_(0, MAX_INT4)
            codes[j] = q
            errors[i] = (col - ((q - 8) * s + z)) / u[j, j]
            block[i + 1:].addcmul_(u[j, j + 1:end, None], errors[i], value=-1)
        w[:, end:].addmm_(errors.T, u[start:end, end:], alpha=-1)

    return codes.T.contiguous(), torch.cat(scales, 1), torch.cat(zeros, 1)
