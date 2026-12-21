import pytest
import torch
from torch import nn

from embodiq.quant.api import make_quant_apply
from embodiq.quant.calib_probe import CalibDriftProbe
from embodiq.quant.fp8 import FP8Linear
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantSpec


def test_static_clips_at_fixed_bound_before_fp8_cast():
    fp = nn.Linear(2, 2, bias=False)
    fp.weight.data.copy_(torch.eye(2))
    layer = FP8Linear(fp, torch.tensor([[-2., 1.]]), dynamic=False)
    x = torch.tensor([[20., -20.], [0., 0.]])
    with CalibDriftProbe(layer, {"pre_quant": layer.calib_absmax}) as probe:
        y = layer(x)
    torch.testing.assert_close(y, x.clamp(-2, 2))
    assert probe.summary()["pre_quant"]["clip_rate"] == .5
    assert probe.summary()["pre_quant"]["max_ratio"] == 10
    torch.testing.assert_close(FP8Linear(fp)(x), x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dynamic", [True, False])
def test_policy_fp8_storage_and_fp16_gemm(dynamic):
    torch.manual_seed(17)
    fp = nn.Linear(257, 256, device="cuda", dtype=torch.float16)
    root = nn.Module()
    root.projector = nn.Sequential(fp)
    spec = QuantSpec("fp8", options={"dynamic": dynamic})
    calib = None if dynamic else {"projector.0": torch.tensor([[2.] * 257])}
    apply = make_quant_apply(spec, scopes={"projector"}, calibration=calib, verbose=False)
    report = apply({"model": root}, "vla_adapter")
    layer = root.projector[0]
    assert report.swap.n_replaced == 1 and isinstance(layer, FP8Linear)
    assert report.accounting()["by_decision"] == {"fp8": {"n": 1, "params": 257 * 256}}
    assert report.layers[0].kernel == "FP8Linear"
    assert spec.w_bit == 8 and layer.qweight.dtype == torch.float8_e4m3fn
    assert report.layers[0].bytes_q == 257 * 256 + 4 * (256 + int(not dynamic))

    def roundtrip(t, peak):
        scale = peak / 448
        return (t / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale

    w = fp.weight.detach().float()
    x = torch.randn(2, 7, 257, device="cuda", dtype=torch.float16)
    x[0] *= .01
    ref_w = roundtrip(w, w.abs().amax(1, keepdim=True))
    ref_x = roundtrip(x.float(), x.float().abs().amax(-1, keepdim=True) if dynamic else 2.)
    expected = nn.functional.linear(ref_x.half(), ref_w.half(), fp.bias)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    fake = get_method("fp8").build(fp, QuantSpec("fp8", simulated=True, options=spec.options),
                                   None if dynamic else calib["projector.0"])
    ref = nn.functional.linear(ref_x, ref_w, fp.bias.float()).half()
    torch.testing.assert_close(fake(x), ref, rtol=0, atol=0)
    torch.testing.assert_close(layer.fake_forward(x), ref, rtol=0, atol=0)
