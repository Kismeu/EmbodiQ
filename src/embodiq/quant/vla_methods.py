"""Embodied / VLA-specific and industrial quantization modules (pure PyTorch).

Includes a portable W4 RTN layer and six methods compatible with embodiq.quant.swap:
- nf4:      NormalFloat-4 (BitsAndBytes QLoRA 16-level Gaussian codebook, calibration-free)
- hqq:      Half-Quadratic Quantization (Lp=0.7 proximal shrinkage, calibration-free)
- quarot:   Block Hadamard rotation W4A8 (outlier suppression without calibration)
- quantvla: CVPR 2026 scale-calibrated PTQ with output-head residual energy balancing
- qvla:     ICLR 2026 action-centric channel-wise mixed-bit allocation (8/4/3-bit)
- eaqvla:   2025 encoding-aligned channel scaling + asymmetric W4 quantization
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

# Exact 16-level NormalFloat-4 codebook (Dettmers et al., QLoRA)
_NF4_LEVELS = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)


def _pack_u4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in [0, 15] along last dim (2 nibbles per byte)."""
    if q.shape[-1] % 2:
        q = F.pad(q, (0, 1))  # The last high nibble is unused.
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    return (lo | hi).to(torch.uint8)


def _unpack_u4(packed: torch.Tensor, width: int | None = None) -> torch.Tensor:
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out[..., :width]


def _hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Normalized Sylvester Hadamard matrix H of size (n, n), H @ H.T = I."""
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (n ** -0.5)


def _best_hadamard_block(in_features: int, max_block: int = 64) -> int:
    b = max_block
    while b > 1 and (in_features % b) != 0:
        b //= 2
    return b


def _group_asym_quant(w: torch.Tensor, group_size: int, n_bits: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_f, in_f = w.shape
    g = group_size if (in_f % group_size == 0) else in_f
    wg = w.reshape(out_f, in_f // g, g)
    qmax = float((1 << n_bits) - 1)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    scale = (wmax - wmin).clamp_min(1e-8) / qmax
    zero = (-wmin / scale).round().clamp_(0.0, qmax)
    q = (wg / scale + zero).round().clamp_(0.0, qmax).to(torch.uint8)
    return q, scale.squeeze(-1), zero.squeeze(-1)


class RTNLinear(nn.Module):
    """Packed group-wise W4 round-to-nearest without a tinygemm dependency."""

    def __init__(self, linear: nn.Linear, group_size: int = 128):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.group_size = group_size
        w = linear.weight.detach().float()
        if self.in_features % group_size:
            w = F.pad(w, (0, -self.in_features % group_size))
        q, scales, zeros = _group_asym_quant(w, group_size)
        self.register_buffer("packed", _pack_u4(q))
        self.register_buffer("scales", scales.half().unsqueeze(-1))
        self.register_buffer("zeros", zeros.byte().unsqueeze(-1))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self) -> torch.Tensor:
        w = (_unpack_u4(self.packed, self.group_size).float() - self.zeros) * self.scales
        return w.flatten(1)[:, :self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.dequantized().to(x.dtype), bias)


class NF4Linear(nn.Module):
    """NormalFloat-4 group-wise quantized linear layer (QLoRA / BitsAndBytes NF4)."""

    def __init__(self, linear: nn.Linear, group_size: int = 64):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        w = linear.weight.detach().float()
        g = group_size if (self.in_features % group_size == 0) else (128 if self.in_features % 128 == 0 else self.in_features)
        self.group_size = g
        wg = w.reshape(self.out_features, self.in_features // g, g)
        absmax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        wn = wg / absmax
        codebook = torch.tensor(_NF4_LEVELS, dtype=torch.float32, device=w.device)
        mids = 0.5 * (codebook[:-1] + codebook[1:])
        idx = torch.bucketize(wn.contiguous(), mids).to(torch.uint8)
        self.register_buffer("packed", _pack_u4(idx.reshape(self.out_features, self.in_features)))
        self.register_buffer("absmax", absmax.squeeze(-1).to(torch.float16))
        self.register_buffer("codebook", codebook)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self) -> torch.Tensor:
        idx = _unpack_u4(self.packed, self.in_features).long()
        vals = self.codebook[idx].reshape(self.out_features, self.in_features // self.group_size, self.group_size)
        return (vals * self.absmax.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)


class HQQLinear(nn.Module):
    """Half-Quadratic Quantization (Lp=0.7 proximal shrinkage, calibration-free W4)."""

    def __init__(self, linear: nn.Linear, group_size: int = 128, n_iters: int = 12, lp_norm: float = 0.7):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        w = linear.weight.detach().float()
        g = group_size if (self.in_features % group_size == 0) else self.in_features
        self.group_size = g
        wg = w.reshape(self.out_features, self.in_features // g, g)
        wmin = wg.amin(dim=-1, keepdim=True)
        wmax = wg.amax(dim=-1, keepdim=True)
        scale = (wmax - wmin).clamp_min(1e-8) / 15.0
        zero = (-wmin / scale).round().clamp_(0.0, 15.0)
        beta, kappa = 1.0, 1.01
        for _ in range(n_iters):
            q = (wg / scale + zero).round().clamp_(0.0, 15.0)
            wr = (q - zero) * scale
            err = wg - wr
            # Lp proximal shrinkage on heavy-tailed quantization residuals
            shrink = (err.abs() - (1.0 / beta) * err.abs().clamp_min(1e-6).pow(lp_norm - 1.0)).clamp_min(0.0)
            z_aux = torch.sign(err) * shrink
            zero = (q - (wg - z_aux) / scale).mean(dim=-1, keepdim=True).clamp_(0.0, 15.0)
            beta *= kappa
        q = (wg / scale + zero).round().clamp_(0.0, 15.0).to(torch.uint8)
        self.register_buffer("packed", _pack_u4(q.reshape(self.out_features, self.in_features)))
        self.register_buffer("scales", scale.squeeze(-1).to(torch.float16))
        self.register_buffer("zeros", zero.squeeze(-1).to(torch.float16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self) -> torch.Tensor:
        q = _unpack_u4(self.packed, self.in_features).float().reshape(self.out_features, -1, self.group_size)
        return ((q - self.zeros.float().unsqueeze(-1)) * self.scales.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)


class QuaRotLinear(nn.Module):
    """Block-Hadamard rotated W4A8 linear (QuaRot / SpinQuant outlier suppression)."""

    def __init__(self, linear: nn.Linear, group_size: int = 128, act_bits: int = 8):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.act_bits = act_bits
        w = linear.weight.detach().float()
        blk = _best_hadamard_block(self.in_features, max_block=64)
        self.had_block = blk
        h = _hadamard(blk, w.device)
        w_rot = (w.reshape(self.out_features, self.in_features // blk, blk) @ h.T).reshape(self.out_features, self.in_features)
        g = group_size if (self.in_features % group_size == 0) else self.in_features
        self.group_size = g
        q, scales, zeros = _group_asym_quant(w_rot, g, n_bits=4)
        self.register_buffer("packed", _pack_u4(q.reshape(self.out_features, self.in_features)))
        self.register_buffer("scales", scales.to(torch.float16))
        self.register_buffer("zeros", zeros.to(torch.float16))
        self.register_buffer("hadamard", h.to(torch.float16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def _w_rot_dequant(self) -> torch.Tensor:
        q = _unpack_u4(self.packed, self.in_features).float().reshape(self.out_features, -1, self.group_size)
        return ((q - self.zeros.float().unsqueeze(-1)) * self.scales.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def dequantized(self) -> torch.Tensor:
        w_rot = self._w_rot_dequant()
        h = self.hadamard.float()
        return (w_rot.reshape(self.out_features, self.in_features // self.had_block, self.had_block) @ h).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.float().reshape(-1, self.in_features)
        h = self.hadamard.float()
        x_rot = (x2.reshape(-1, self.in_features // self.had_block, self.had_block) @ h.T).reshape(-1, self.in_features)
        # Dynamic per-token INT8 activation quantization in rotated space
        qmax = float((1 << (self.act_bits - 1)) - 1)
        ascale = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        xq = (x_rot / ascale).round().clamp_(-qmax, qmax) * ascale
        w_rot = self._w_rot_dequant().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(xq.to(x.dtype), w_rot, bias).reshape(*orig_shape[:-1], self.out_features)


class QuantVLALinear(nn.Module):
    """QuantVLA (CVPR 2026): Scale-calibrated W4 PTQ with output-head residual energy balancing."""

    def __init__(self, linear: nn.Linear, inputs: torch.Tensor | None = None, group_size: int = 128):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        w = linear.weight.detach().float()
        g = group_size if (self.in_features % group_size == 0) else self.in_features
        self.group_size = g
        # Mild 99.5% outlier clipping per group before INT4 quantization
        wg = w.reshape(self.out_features, self.in_features // g, g)
        abs_clip = torch.quantile(wg.abs(), 0.995, dim=-1, keepdim=True).clamp_min(1e-8)
        w_clip = wg.clamp(-abs_clip, abs_clip).reshape(self.out_features, self.in_features)
        q, scales, zeros = _group_asym_quant(w_clip, g, n_bits=4)

        # Output Head Balancing: closed-form per-output-channel energy match on calibration activations
        gamma = torch.ones(self.out_features, dtype=torch.float32, device=w.device)
        if inputs is not None and inputs.numel() > 0:
            x = inputs.detach().float().reshape(-1, self.in_features).to(w.device)
            if x.shape[0] > 512:
                x = x[:512]
            wq = ((q.float() - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(self.out_features, self.in_features)
            y_ref = x @ w.T
            y_q = x @ wq.T
            num = (y_ref * y_q).sum(dim=0)
            den = (y_q * y_q).sum(dim=0).clamp_min(1e-8)
            gamma = (num / den).clamp(0.85, 1.15)
        scales_bal = scales * gamma.unsqueeze(-1)
        self.register_buffer("packed", _pack_u4(q.reshape(self.out_features, self.in_features)))
        self.register_buffer("scales", scales_bal.to(torch.float16))
        self.register_buffer("zeros", zeros.to(torch.float16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self) -> torch.Tensor:
        q = _unpack_u4(self.packed, self.in_features).float().reshape(self.out_features, -1, self.group_size)
        return ((q - self.zeros.float().unsqueeze(-1)) * self.scales.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)


class QVLALinear(nn.Module):
    """QVLA (ICLR 2026): Action-centric channel-wise mixed-bit allocation (10% 8-bit / 80% 4-bit / 10% 3-bit)."""

    def __init__(self, linear: nn.Linear, inputs: torch.Tensor | None = None, group_size: int = 128):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        w = linear.weight.detach().float()
        g = group_size if (self.in_features % group_size == 0) else self.in_features
        self.group_size = g

        # Per-input-channel action sensitivity importance score: ||W[:,j]||_2 * E[|x_j|]
        w_norm = w.norm(dim=0)
        if inputs is not None and inputs.numel() > 0:
            x_mag = inputs.detach().float().reshape(-1, self.in_features).to(w.device).abs().mean(dim=0)
            imp = w_norm * x_mag.clamp_min(1e-6)
        else:
            imp = w_norm
        k_hi = max(1, int(round(self.in_features * 0.10)))
        k_lo = max(1, int(round(self.in_features * 0.10)))
        order = torch.argsort(imp)
        lo_idx = order[:k_lo]
        hi_idx = order[-k_hi:]

        # Base 4-bit group quantization across all channels
        q4, scales, zeros = _group_asym_quant(w, g, n_bits=4)
        # Re-quantize bottom 10% insensitive channels to 3-bit inside the 4-bit grid
        w_lo = w[:, lo_idx]
        lo_min = w_lo.amin(dim=0, keepdim=True)
        lo_max = w_lo.amax(dim=0, keepdim=True)
        lo_sc = (lo_max - lo_min).clamp_min(1e-8) / 7.0
        w_lo_q = ((w_lo - lo_min) / lo_sc).round().clamp_(0.0, 7.0) * lo_sc + lo_min

        # Keep top 10% action-critical channels at INT8 per-channel precision
        w_hi = w[:, hi_idx]
        hi_sc = w_hi.abs().amax(dim=0, keepdim=True).clamp_min(1e-8) / 127.0
        q_hi = (w_hi / hi_sc).round().clamp_(-127.0, 127.0).to(torch.int8)

        # Store 3-bit channels directly into base W4 representation for unified packing
        w_base = w.clone()
        w_base[:, lo_idx] = w_lo_q
        q4, scales, zeros = _group_asym_quant(w_base, g, n_bits=4)

        self.register_buffer("packed", _pack_u4(q4.reshape(self.out_features, self.in_features)))
        self.register_buffer("scales", scales.to(torch.float16))
        self.register_buffer("zeros", zeros.to(torch.float16))
        self.register_buffer("hi_idx", hi_idx.to(torch.int32))
        self.register_buffer("hi_q", q_hi)
        self.register_buffer("hi_scale", hi_sc.squeeze(0).to(torch.float16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self) -> torch.Tensor:
        q = _unpack_u4(self.packed, self.in_features).float().reshape(self.out_features, -1, self.group_size)
        w = ((q - self.zeros.float().unsqueeze(-1)) * self.scales.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)
        w[:, self.hi_idx.long()] = self.hi_q.float() * self.hi_scale.float().unsqueeze(0)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)


class EaqVLALinear(nn.Module):
    """EaqVLA (2025): Encoding-aligned channel scaling + asymmetric W4 quantization."""

    def __init__(self, linear: nn.Linear, inputs: torch.Tensor | None = None, group_size: int = 128, beta: float = 0.25):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        w = linear.weight.detach().float()
        g = group_size if (self.in_features % group_size == 0) else self.in_features
        self.group_size = g

        if inputs is not None and inputs.numel() > 0:
            x = inputs.detach().float().reshape(-1, self.in_features).to(w.device)
            x_rms = x.pow(2).mean(dim=0).sqrt()
            w_rms = w.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)
            raw_s = (x_rms.clamp_min(1e-5) / w_rms).pow(beta).clamp(0.75, 1.35)
            enc_scale = torch.where(x_rms > 1e-5, raw_s, torch.ones_like(raw_s))
        else:
            enc_scale = torch.ones(self.in_features, dtype=torch.float32, device=w.device)

        q, scales, zeros = _group_asym_quant(w * enc_scale.unsqueeze(0), g, n_bits=4)
        self.register_buffer("packed", _pack_u4(q.reshape(self.out_features, self.in_features)))
        self.register_buffer("scales", scales.to(torch.float16))
        self.register_buffer("zeros", zeros.to(torch.float16))
        self.register_buffer("enc_scale", enc_scale.to(torch.float16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self) -> torch.Tensor:
        q = _unpack_u4(self.packed, self.in_features).float().reshape(self.out_features, -1, self.group_size)
        w_s = ((q - self.zeros.float().unsqueeze(-1)) * self.scales.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)
        return w_s / self.enc_scale.float().unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)
