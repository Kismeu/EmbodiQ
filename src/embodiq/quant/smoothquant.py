"""SmoothQuant W8A8 with per-output weights and per-token or static activations."""
import torch
from torch import nn
from torch.nn.functional import pad

from embodiq.quant.pack import dequantize_int8_per_channel, quantize_int8_per_channel


class SmoothQuantLinear(nn.Module):
    """Probe 'smoothed' against calib_absmax to measure drift before clipping."""

    def __init__(self, linear: nn.Linear, inputs: torch.Tensor, alpha=0.5, dynamic=True, simulated=False):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.dynamic = dynamic
        self.simulated = simulated
        self.smoothed = nn.Identity()
        w = linear.weight.detach().float()
        x = inputs.detach().reshape(-1, self.in_features).to(w)
        xmax = x.abs().amax(0)
        wmax = w.abs().amax(0).clamp_min(1e-8)
        # Keep scale=1 for channels silent in calibration to avoid blowing up active OOD channels.
        raw_s = (xmax.clamp_min(1e-6).pow(alpha) / wmax.pow(1 - alpha)).clamp(1e-2, 1e2)
        s = torch.where(xmax > 1e-5, raw_s, torch.ones_like(raw_s))
        q, scales = quantize_int8_per_channel(w * s)
        self.register_buffer("smooth_scale", s)
        self.register_buffer("calib_absmax", (xmax / s).amax())
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self):
        return dequantize_int8_per_channel(self.qweight, self.scales) / self.smooth_scale

    def forward(self, x):
        z = self.smoothed(x.float() / self.smooth_scale).reshape(-1, self.in_features)
        peak = z.abs().amax(1, keepdim=True) if self.dynamic else self.calib_absmax
        scale = peak.clamp_min(1e-8) / 127
        qx = (z / scale).round().clamp_(-127, 127).to(torch.int8)
        if self.simulated:
            w = dequantize_int8_per_channel(self.qweight, self.scales)
            y = torch.nn.functional.linear(qx.float() * scale, w)
        elif qx.is_cuda and self.in_features % 8 == self.out_features % 8 == 0:
            # CUDA _int_mm requires at least 17 rows, even for single-token decoding.
            m = qx.shape[0]
            if m <= 16:
                qx = pad(qx, (0, 0, 0, 17 - m))
            y = torch._int_mm(qx, self.qweight.T)[:m].float() * scale * self.scales
        else:
            y = (qx.float() @ self.qweight.float().T) * scale * self.scales
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)
