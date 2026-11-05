"""kernel="triton": packing round trip, the effective weight, and agreement with tinygemm."""
import pytest
import torch

from embodiq.quant import triton_w4
from embodiq.quant.pack import dequantize_int4, group_quantize_int4
from embodiq.quant.qlinear import Int8Linear, QuantLinear
from embodiq.quant.spec import QuantSpec

cuda = pytest.mark.skipif(not triton_w4.available(), reason="needs CUDA + Triton")


def quantized(n, k, g=128, seed=0):
    torch.manual_seed(seed)
    w = torch.randn(n, k) * .02
    return (w, *group_quantize_int4(w, g))


def test_pack_round_trip_and_effective_weight():
    w, q, s, z = quantized(96, 384)
    codes, st, zt = triton_w4.pack(q, s, z, 128)
    assert codes.shape == (192, 96) and codes.dtype == torch.uint8 and st.shape == (3, 96)
    assert torch.equal(triton_w4.unpack(codes, 128), q)
    ref = dequantize_int4(q, s.to(torch.bfloat16).float(), z.to(torch.bfloat16).float(), 128)
    got = triton_w4.dequantize(codes, st, zt, 128)
    assert float((got - ref).abs().max()) <= float(ref.abs().max()) * 2 ** -7   # one bf16 rounding


def test_config_rule_is_deterministic():
    assert triton_w4.config(8, 896, 896) == (16, 64, 4, 3)
    assert triton_w4.config(261, 1024, 4096) == (16, 64, 4, 3)   # (M, N, K): K = 4 N
    assert triton_w4.config(512, 8704, 2176) == (128, 64, 4, 2)
    assert triton_w4.config(621, 896, 896) == (32, 64, 4, 3)


def test_spec_hash_separates_the_kernels():
    assert QuantSpec(method='rtn').spec_hash == '5ef2ddd0'                     # unchanged default
    assert QuantSpec(method='rtn', kernel='triton').spec_hash != '5ef2ddd0'
    assert QuantSpec(method='rtn', kernel='triton').id == 'rtn-w4g128-triton'


def test_cpu_fallback_matches_the_effective_weight():
    w, *_ = quantized(64, 256)
    lin = torch.nn.Linear(256, 64)
    lin.weight.data = w
    m = QuantLinear.from_linear(lin, 128, kernel="triton")
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x.float(), m.dequantized(), lin.bias.float())
    assert torch.allclose(m(x).float(), ref, rtol=2e-2, atol=2e-2)


@cuda
@pytest.mark.parametrize("m,k,n", [(1, 4096, 4096), (8, 896, 896), (65, 896, 896), (261, 4096, 1024),
                                   (621, 896, 4864), (256, 1152, 4304), (300, 1152, 100), (17, 128, 8)])
def test_kernel_matches_the_exact_product(m, k, n):
    w, q, s, z = quantized(n, k)
    codes, st, zt = (t.cuda() for t in triton_w4.pack(q, s, z, 128))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ triton_w4.dequantize(codes, st, zt, 128).T
    y = triton_w4.matmul(x, codes, st, zt, 128).float()
    assert float((y - ref).norm() / ref.norm()) < 5e-3
    assert torch.equal(y, triton_w4.matmul(x, codes, st, zt, 128).float())      # cached launch, same bits


@cuda
@pytest.mark.parametrize("awq,hsa", [(False, False), (True, False), (False, True)])
def test_quantlinear_triton_agrees_with_tinygemm(awq, hsa):
    torch.manual_seed(1)
    lin = torch.nn.Linear(1024, 512).cuda().to(torch.bfloat16)
    scale = torch.rand(1024, device="cuda") + .5 if awq else None
    ridx = torch.arange(0, 1024, 97, device="cuda") if hsa else None
    rval = torch.randn(512, ridx.numel(), device="cuda") * 1e-3 if hsa else None
    a = QuantLinear.from_linear(lin, 128, input_scale=scale, residual_idx=ridx, residual_val=rval)
    b = QuantLinear.from_linear(lin, 128, input_scale=scale, residual_idx=ridx, residual_val=rval, kernel="triton")
    assert float((a.dequantized() - b.dequantized()).abs().max()) <= float(a.dequantized().abs().max()) * 2 ** -6
    x = torch.randn(3, 200, 1024, device="cuda", dtype=torch.bfloat16)
    ya, yb = a(x).float(), b(x).float()
    assert ya.shape == yb.shape == (3, 200, 512)
    assert float((ya - yb).norm() / ya.norm()) < 1e-2


@cuda
def test_fast_int8_is_the_same_function():
    torch.manual_seed(2)
    lin = torch.nn.Linear(4304, 1152).cuda().to(torch.bfloat16)
    x = torch.randn(256, 4304, device="cuda", dtype=torch.bfloat16)
    slow, fast = Int8Linear(lin)(x).float(), Int8Linear(lin, fast=True)(x).float()
    assert float((slow - fast).norm() / slow.norm()) < 1e-2


@cuda
def test_launch_cache_survives_freed_layers_reused_memory():
    # same shape, built and freed one after another (their buffers land at the same address)
    torch.manual_seed(3)
    x = torch.randn(40, 256, device="cuda", dtype=torch.bfloat16)
    for awq, bias in [(False, False), (True, False), (False, True), (True, True)]:
        lin = torch.nn.Linear(256, 128, bias=bias).cuda().to(torch.bfloat16)
        scale = torch.rand(256, device="cuda") + .5 if awq else None
        a = QuantLinear.from_linear(lin, 128, input_scale=scale)
        b = QuantLinear.from_linear(lin, 128, input_scale=scale, kernel="triton")
        ya, yb = a(x).float(), b(x).float()
        assert float((ya - yb).norm() / ya.norm()) < 1e-2, (awq, bias)
        del lin, a, b


def test_kernel_flows_from_config_to_commands_and_the_report(tmp_path, monkeypatch):
    import json
    from embodiq import pipeline as p
    from embodiq.config import validate_config
    from test_pipeline import config, fake_bind, fake_worker
    cfg = config(tmp_path)
    cfg['quantization']['rtn']['kernel'] = 'triton'
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    plan = p.read(root / 'plan.json')
    rtn = next(s for s in plan['stages'] if s['job_id'].startswith('rollout.') and s['job']['quant'] == 'rtn')
    fp16 = next(s for s in plan['stages'] if s['job_id'].startswith('rollout.') and s['job']['quant'] == 'fp16')
    cmd, _ = p.stage_command(root, plan, rtn, 0)
    assert cmd[cmd.index('--kernel') + 1] == 'triton'
    assert '--kernel' not in p.stage_command(root, plan, fp16, 0)[0]
    bad = json.loads(json.dumps(cfg)); bad['quantization']['rtn']['kernel'] = 'cuda'
    assert any('kernel' in e for e in validate_config(bad))
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    monkeypatch.setattr(p, 'run_child', fake_worker)
    assert p.execute_pipeline(root) == 0
    assert any('Triton' in c for c in p.read(root / 'report/report.json')['caveats'])
