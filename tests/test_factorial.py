import pytest
import torch
from torch import nn

from embodiq.quant.factorial import kernel_conformance, module_factorial_replay
from embodiq.quant.qlinear import QuantLinear, SimQuantLinear
from embodiq.quant import triton_w4


def test_kernel_conformance_uses_qlinear_cpu_path():
    torch.manual_seed(3)
    fp = nn.Linear(256, 16)
    fake = SimQuantLinear(fp, 128)
    real = QuantLinear.from_linear(fp, 128, kernel="triton")
    out = kernel_conformance(fp, fake, real, torch.randn(5, 256))
    assert set(out) == {"fake", "real", "real_vs_fake"}
    assert all(set(row) == {"mae", "max_abs_err", "rel_l2", "cos_sim"} for row in out.values())
    assert out["real"]["rel_l2"] < .2


@pytest.mark.skipif(not triton_w4.available(), reason="needs CUDA + Triton")
def test_kernel_conformance_runs_real_cuda_kernel():
    torch.manual_seed(4)
    fp = nn.Linear(256, 16, device="cuda", dtype=torch.bfloat16)
    fake = SimQuantLinear(fp, 128).cuda()
    real = QuantLinear.from_linear(fp, 128, kernel="triton")
    x = torch.randn(7, 256, device="cuda", dtype=torch.bfloat16)
    out = kernel_conformance(fp, fake, real, x)
    assert out["real"]["rel_l2"] < .2
    assert out["real_vs_fake"]["rel_l2"] < .02


def test_full_factorial_effects_and_non_monotonic_cells():
    class Model(nn.Module):
        def __init__(self, active):
            super().__init__()
            self.active = active

        def forward(self, x):
            delta = sum({"A": 1.0, "B": -.9, "C": .2}[name] for name in self.active)
            return x + delta

    out = module_factorial_replay(lambda active: Model(active), ["A", "B"], torch.zeros(4))
    assert len(out["cells"]) == 4
    assert out["errors"]["A"] == pytest.approx(1.0)
    assert out["errors"]["B"] == pytest.approx(.9)
    assert out["interactions"]["A:B"] == pytest.approx(-1.8)
    assert "A+B" in out["non_monotonic"]
