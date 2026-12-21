import pytest
import torch
from torch import nn

from embodiq.quant.calib_probe import CalibDriftProbe
from embodiq.quant.smoothquant import SmoothQuantLinear


def test_channel_smoothing_and_static_clipping():
    fp = nn.Linear(2, 2, bias=False)
    fp.weight.data.copy_(torch.diag(torch.tensor([1., 4.])))
    calib = torch.tensor([[16., -1.], [-8., 2.]])
    layer = SmoothQuantLinear(fp, calib, dynamic=False)
    torch.testing.assert_close(layer.smooth_scale, torch.tensor([4., .5 ** .5]))
    torch.testing.assert_close(layer.dequantized(), fp.weight)
    x = torch.tensor([[32., 0.]])
    with CalibDriftProbe(layer, {"smoothed": layer.calib_absmax}) as probe:
        y = layer(x)
    assert probe.summary()["smoothed"]["clip_rate"] == .5
    assert probe.summary()["smoothed"]["max_ratio"] == 2
    torch.testing.assert_close(y, torch.tensor([[16., 0.]]))
    torch.testing.assert_close(SmoothQuantLinear(fp, calib)(x), fp(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dynamic,shape", [(False, (1, 128)), (True, (2, 31, 128))])
def test_cuda_int8_matches_explicit_w8a8(dynamic, shape):
    torch.manual_seed(11)
    fp = nn.Linear(128, 64, device="cuda", dtype=torch.float16)
    calib = torch.randn(256, 128, device="cuda")
    layer = SmoothQuantLinear(fp, calib, dynamic=dynamic)
    x = torch.randn(*shape, device="cuda", dtype=torch.float16)
    z = x.float() / layer.smooth_scale
    peak = z.abs().amax(-1, keepdim=True) if dynamic else layer.calib_absmax
    codes = (z / (peak / 127)).round().clamp(-127, 127)
    ref = (codes @ layer.qweight.float().T) * (peak / 127) * layer.scales + fp.bias
    y = layer(x)
    assert layer.qweight.dtype == torch.int8
    torch.testing.assert_close(y, ref.half(), rtol=0, atol=0)
    assert float((y - fp(x).detach()).norm() / y.norm()) < .02
