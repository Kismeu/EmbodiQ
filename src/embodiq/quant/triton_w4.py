"""INT4 x BF16 matmul for many tokens per call: a fused Triton kernel (``kernel="triton"``).

tinygemm (``aten._weight_int4pack_mm``) is built for decoding, a handful of tokens per
call. VLA-Adapter calls its quantized layers with 256-621 tokens (vision encoders, LLM,
projector), where tinygemm was measured 2-6x slower than the bf16 matmul it replaces
(L40, 2026-11-04: 35.5 ms vs 10.8 ms of GPU time per action). This kernel reads the
same 4-bit codes and dequantizes them in registers before the tensor-core dot:
16.0 ms on the same shapes.

Layout (``pack``): codes ``[K // 2, N]`` uint8 with N contiguous, so a tile's weight loads
are coalesced; in each 128-wide (``group_size``) K group the low nibbles hold its first
half of the inputs and the high nibbles the second half. Scales and zeros are
``[K // g, N]`` bf16. Dequantization is the repository's ``(q - 8) * scale + zero``.

Tile configuration is a fixed rule on the call shape (not timing-based autotuning), so a
layer's arithmetic, and therefore every result, is the same on every run. Compiled kernels
are cached per configuration and argument specialization and launched directly: the
regular Triton 2.2 launch path costs ~70 us of CPU per call, the direct one ~14 us.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments still import the module
    triton = None


def pack(q: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int):
    """(q [N, K] uint8 0..15, scales/zeros [N, K/g]) -> (codes [K/2, N], scales [K/g, N], zeros [K/g, N])."""
    n, k = q.shape
    b = q.reshape(n, k // group_size, 2, group_size // 2)
    codes = (b[:, :, 0] | (b[:, :, 1] << 4)).reshape(n, k // 2).T.contiguous()
    return codes, scales.to(torch.bfloat16).T.contiguous(), zeros.to(torch.bfloat16).T.contiguous()


def unpack(codes: torch.Tensor, group_size: int) -> torch.Tensor:
    """codes [K/2, N] -> q [N, K] uint8 (inverse of ``pack`` for the codes)."""
    half, n = codes.shape
    c = codes.T.reshape(n, (2 * half) // group_size, group_size // 2)
    return torch.stack([c & 15, c >> 4], dim=2).reshape(n, 2 * half)


def dequantize(codes, scales, zeros, group_size) -> torch.Tensor:
    """The effective weight [N, K] fp32, exactly as the kernel forms it (fp32 then bf16)."""
    q = unpack(codes, group_size).float()
    n, k = q.shape
    s = scales.T.float().repeat_interleave(group_size, dim=1)
    z = zeros.T.float().repeat_interleave(group_size, dim=1)
    return ((q - 8.0) * s + z).to(torch.bfloat16).float()


def config(m: int, n: int, k: int) -> tuple[int, int, int, int]:
    """(BLOCK_M, BLOCK_N, num_warps, num_stages) for one call shape; measured on L40."""
    if m <= 16 or k >= 4 * n:
        return 16, 64, 4, 3
    if n >= 4 * k and n * k >= 8 << 20:
        return 128, 64, 4, 2
    return 32, 64, 4, 3


if triton is not None:
    @triton.jit
    def _kernel(x_ptr, q_ptr, s_ptr, z_ptr, sinv_ptr, b_ptr, y_ptr, M, N, K, sxm, sym,
                GS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                HAS_SINV: tl.constexpr, HAS_BIAS: tl.constexpr):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        half = tl.arange(0, GS // 2)
        mm, mn = rm[:, None] < M, rn[None, :] < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, K // GS):
            s = tl.load(s_ptr + g * N + rn, mask=rn < N, other=0.).to(tl.float32)[None, :]
            z = tl.load(z_ptr + g * N + rn, mask=rn < N, other=0.).to(tl.float32)[None, :]
            q = tl.load(q_ptr + (g * (GS // 2) + half)[:, None] * N + rn[None, :], mask=mn, other=0)
            lo = (((q & 15).to(tl.float32) - 8.) * s + z).to(tl.bfloat16)
            hi = (((q >> 4).to(tl.float32) - 8.) * s + z).to(tl.bfloat16)
            ka, kb = g * GS + half, g * GS + GS // 2 + half
            xa = tl.load(x_ptr + rm[:, None] * sxm + ka[None, :], mask=mm, other=0.)
            xb = tl.load(x_ptr + rm[:, None] * sxm + kb[None, :], mask=mm, other=0.)
            if HAS_SINV:  # AWQ: x * (1/s), rounded to bf16 as a separate bf16 multiply would be
                xa = (xa.to(tl.float32) * tl.load(sinv_ptr + ka).to(tl.float32)[None, :]).to(tl.bfloat16)
                xb = (xb.to(tl.float32) * tl.load(sinv_ptr + kb).to(tl.float32)[None, :]).to(tl.bfloat16)
            acc += tl.dot(xa, lo)
            acc += tl.dot(xb, hi)
        if HAS_BIAS:
            acc += tl.load(b_ptr + rn, mask=rn < N, other=0.).to(tl.float32)[None, :]
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :], acc.to(tl.bfloat16), mask=mm & mn)

_COMPILED: dict = {}


def matmul(x: torch.Tensor, codes, scales, zeros, group_size: int, s_inv=None, bias=None) -> torch.Tensor:
    """x [M, K] bf16, rows contiguous -> (x * s_inv) @ W_hat^T + bias, [M, N] bf16."""
    m, k = x.shape
    n = codes.shape[1]
    y = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    if m == 0:
        return y
    # A compiled kernel is fixed by everything it was specialized on: the shape, the
    # flags, and alignment of the input (layer buffers are fresh allocations, always
    # aligned). Never key on addresses: a freed layer's memory is reused by the next one.
    key = (m, n, k, group_size, s_inv is not None, bias is not None,
           x.data_ptr() % 16 == 0, x.stride(0) % 16 == 0, x.device.index)
    hit = _COMPILED.get(key)
    if hit is not None:
        compiled, grid, constants = hit
        compiled[grid](x, codes, scales, zeros, s_inv if s_inv is not None else codes,
                       bias if bias is not None else codes, y, m, n, k, x.stride(0), y.stride(0), *constants)
        return y
    bm, bn, warps, stages = config(m, n, k)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), 1)
    compiled = _kernel[grid[:2]](x, codes, scales, zeros, s_inv if s_inv is not None else codes,
                                 bias if bias is not None else codes, y, m, n, k, x.stride(0), y.stride(0),
                                 GS=group_size, BM=bm, BN=bn, HAS_SINV=s_inv is not None, HAS_BIAS=bias is not None,
                                 num_warps=warps, num_stages=stages)
    # Triton 3.6's direct launcher takes the five constexpr arguments too.
    constants = (group_size, bm, bn, s_inv is not None, bias is not None)
    if tuple(map(int, triton.__version__.split(".")[:2])) < (3, 6):
        constants = ()
    _COMPILED[key] = (compiled, grid, constants)
    return y


def available() -> bool:
    return triton is not None and torch.cuda.is_available()
