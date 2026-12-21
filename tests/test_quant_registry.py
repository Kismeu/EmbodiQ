"""Integration of registered layer builders with the policy swap and real kernels."""
import pytest
import torch
from torch import nn

from embodiq.quant.api import make_quant_apply
from embodiq.quant.calibration import ActivationCollector
from embodiq.quant.gptq import gptq_quantize
from embodiq.quant.pack import dequantize_int4
from embodiq.quant.qlinear import Int8Linear, QuantLinear, SimQuantLinear
from embodiq.quant.registry import METHODS, register_method
from embodiq.quant.smoothquant import SmoothQuantLinear
from embodiq.quant.spec import QuantSpec


def swap(linear, spec, x=None):
    model = nn.Module()
    model.projector = nn.Sequential(linear)
    apply = make_quant_apply(spec, scopes={"projector"}, calibration={"projector.0": x}, verbose=False)
    report = apply({"model": model}, "openvla")
    assert report.swap.n_replaced == 1 and report.swap.checks[0]["ok"]
    return model.projector[0], report.layers[0]


def test_custom_method_and_old_spec_identity(monkeypatch):
    monkeypatch.setattr("embodiq.quant.registry.METHODS", METHODS.copy())

    @register_method("custom", w_bit=8)
    def custom(linear, spec, inputs):
        return Int8Linear(linear, fast=True)

    layer, rec = swap(nn.Linear(264, 256), QuantSpec("custom"))
    assert layer.fast and rec.decision == "int8"
    assert QuantSpec().spec_hash == "5ef2ddd0"
    assert QuantSpec("smoothquant").spec_hash != QuantSpec("smoothquant", options={"dynamic": False}).spec_hash


def test_smoothquant_uses_collector_samples_without_w4_group_constraints():
    torch.manual_seed(31)
    fp = nn.Linear(257, 256)
    with ActivationCollector({"projector.0": fp}) as collector:
        x = torch.randn(16, 257)
        x[:, :64] *= 1e-6  # reversal of smoothing amplifies errors on quiet channels
        fp(x)
    spec = QuantSpec("smoothquant", options={"dynamic": False, "alpha": .4})
    layer, rec = swap(fp, spec, collector.export()["projector.0"])
    assert (layer.dequantized() - fp.weight).norm() / fp.weight.norm() > .05
    assert rec.calib_out_rel_err < .05
    assert spec.w_bit == 8 and rec.group_size is None
    assert isinstance(layer, SmoothQuantLinear) and not layer.dynamic
    assert rec.bytes_q == 257 * 256 + 4 * (257 + 256 + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kernel", ["triton", "tinygemm"])
def test_gptq_real_and_simulated_share_compensated_codes(kernel):
    torch.manual_seed(42)
    fp = nn.Linear(256, 256, device="cuda", dtype=torch.float16)
    x = torch.randn(512, 256, device="cuda", dtype=torch.float16)
    spec = QuantSpec("gptq", group_size="auto", kernel=kernel)
    real, rec = swap(fp, spec, x)
    fake, _ = swap(fp, QuantSpec("gptq", simulated=True), x)
    assert isinstance(real, QuantLinear) and rec.kernel == real.kernel == kernel
    assert isinstance(fake, SimQuantLinear)
    ref = dequantize_int4(*gptq_quantize(fp.weight, x), 128)
    assert torch.equal(fake.weight, ref.half())
    test = torch.randn_like(x[:32])
    y = real(test)
    assert torch.equal(y, real(test))
    assert (fake(test) - y).norm() / y.norm() < .01
