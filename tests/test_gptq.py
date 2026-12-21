import pytest
import torch

from embodiq.quant.gptq import gptq_quantize
from embodiq.quant.pack import dequantize_int4, group_quantize_int4


def test_diagonal_hessian_reduces_to_rtn():
    w = torch.randn(12, 64, generator=torch.Generator().manual_seed(3))
    got = gptq_quantize(w, torch.eye(64), 32)
    assert all(torch.equal(a, b) for a, b in zip(got, group_quantize_int4(w, 32)))


def test_block_compensation_matches_direct_least_squares():
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(20, 16, generator=rng)
    w = torch.randn(5, 16, generator=rng)
    ref = w.clone()
    h = x.T @ x
    h.diagonal().add_(.03 * h.diagonal().mean())
    # Solve the exact remaining-channel problem afresh after each rounding.
    for j in range(16):
        if j % 8 == 0:
            _, scale, zero = group_quantize_int4(ref[:, j:j+8], 8)
        col = ref[:, j:j+1]
        rounded = ((col - zero) / scale).round().clamp(-8, 7) * scale + zero
        update = torch.linalg.solve(h[j+1:, j+1:], h[j+1:, j])
        ref[:, j+1:] += (col - rounded) * update
        col.copy_(rounded)
    got = dequantize_int4(*gptq_quantize(w, x, 8, damp=.03), 8)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gptq_reduces_held_out_error_on_correlated_channels():
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(2, 128, 64, generator=rng) @ torch.randn(64, 256, generator=rng)
    w = torch.randn(128, 256, generator=rng).half().cuda()
    original = w.clone()
    q, s, z = gptq_quantize(w, x[:1])
    assert q.dtype == torch.uint8 and q.max() <= 15
    assert q.shape == w.shape and s.shape == z.shape == (128, 2)
    assert torch.equal(w, original)
    test = x[1].cuda()
    gptq = dequantize_int4(q, s, z, 128)
    rtn = dequantize_int4(*group_quantize_int4(w), 128)
    assert (test @ (w - gptq).T).norm() < .65 * (test @ (w - rtn).T).norm()
