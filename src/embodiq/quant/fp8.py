"""E4M3 weights and activations with FP16 GEMM on GPUs without native FP8."""
import torch
from torch import nn
from torch.nn import functional as F

FP8 = torch.float8_e4m3fn
MAX = torch.finfo(FP8).max


def _encode(x, peak):
    scale = peak.clamp_min(1e-8) / MAX
    return (x / scale).clamp_(-MAX, MAX).to(FP8), scale


class FP8Linear(nn.Module):
    """Scale each output row and either each token or the whole activation tensor.

    Give CalibDriftProbe the 'pre_quant' hook and calib_absmax for a fixed bound.
    """

    def __init__(self, linear: nn.Linear, inputs=None, dynamic=True, simulated=False):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.dynamic = dynamic
        self.simulated = simulated
        self.pre_quant = nn.Identity()
        w = linear.weight.detach().float()
        q, scales = _encode(w, w.abs().amax(1, keepdim=True))
        peak = None if inputs is None else inputs.detach().abs().amax().to(w)
        self.register_buffer("calib_absmax", peak)
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def dequantized(self):
        return self.qweight.float() * self.scales

    def _activation(self, x):
        z = self.pre_quant(x).float()
        peak = z.abs().amax(-1, keepdim=True) if self.dynamic else self.calib_absmax
        q, scale = _encode(z, peak)
        return q.float() * scale

    def fake_forward(self, x):
        bias = None if self.bias is None else self.bias.float()
        return F.linear(self._activation(x), self.dequantized(), bias).to(x.dtype)

    def forward(self, x):
        if self.simulated:
            return self.fake_forward(x)
        bias = None if self.bias is None else self.bias.half()
        return F.linear(self._activation(x).half(), self.dequantized().half(), bias).to(x.dtype)
