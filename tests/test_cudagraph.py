"""CUDA graphs for fixed-shape blocks: same results as eager, per-signature graphs, loud failures."""
import pytest
import torch

from embodiq import pipeline as p

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = torch.nn.Linear(64, 128), torch.nn.Linear(128, 32)

    def forward(self, x, scale=1.0, extra=None):
        y = self.b(torch.nn.functional.gelu(self.a(x))) * scale
        return (y, y.sum(-1)) if extra is None else (y + extra, None)


@cuda
def test_replay_gives_the_eager_result_and_one_graph_per_signature():
    from embodiq.core.cudagraph import WARMUP, graph_method
    torch.manual_seed(0)
    m = Block().cuda()
    eager = Block().cuda()
    eager.load_state_dict(m.state_dict())
    g = graph_method(m, "forward", "block")
    with torch.inference_mode():
        for i in range(WARMUP + 4):
            x = torch.randn(5, 64, device="cuda")
            got, ref = m(x), eager(x)
            assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
        assert len(g.entries) == 1 and g.replays == 4
        x = torch.randn(9, 64, device="cuda")                  # another shape: another graph
        for _ in range(WARMUP + 1):
            assert torch.equal(m(x, scale=2.0)[0], eager(x, scale=2.0)[0])
        assert len(g.entries) == 2
        e = torch.randn(9, 32, device="cuda")
        for _ in range(WARMUP + 1):                            # tensor kwargs are inputs too
            e = e + 1
            assert torch.equal(m(x, extra=e)[0], eager(x, extra=e)[0])


@cuda
def test_blocks_that_cannot_be_recorded_fail_loudly():
    # in a child process: a failed capture leaves the CUDA allocator unusable for the rest
    # of the process (which is why GraphCaptureError must end the run, not fall back)
    import subprocess
    import sys
    code = """
import torch
from embodiq.core.cudagraph import WARMUP, GraphCaptureError, Graphed
x = torch.randn(4, device='cuda')
try:
    Graphed(lambda d: d, 'dict')({'a': x})
except GraphCaptureError as exc:
    print('unsupported:', 'unsupported argument' in str(exc))
g = Graphed(lambda t: t * float(t.sum()), 'syncs')   # host synchronization: not capturable
with torch.inference_mode():
    for _ in range(WARMUP):
        g(x)
    try:
        g(x)
    except GraphCaptureError as exc:
        print('capture:', 'cannot be recorded' in str(exc))
"""
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120,
                         env={**__import__('os').environ, 'PYTHONPATH': str(p.ROOT / 'src')})
    assert 'unsupported: True' in out.stdout and 'capture: True' in out.stdout, out.stderr[-500:]


def test_runtime_option_reaches_vla_adapter_commands_and_the_report(tmp_path, monkeypatch):
    from test_pipeline import fake_bind, fake_worker
    cfg = p.prepare_config(p.ROOT / 'configs/stage_fp16_rtn.json', models=['vla_adapter', 'openvla'],
                           methods=['fp16'], suites=['libero_goal'])
    for model in ('vla_adapter', 'openvla'):
        ck = tmp_path / model
        ck.mkdir()
        (ck / 'w.bin').write_bytes(b'w')
        cfg['models'][model].update(checkpoint=str(ck), repo_root=str(tmp_path))
    cfg['runtime']['cuda_graphs'] = True
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    plan = p.read(root / 'plan.json')
    cmds = {s['job']['model']: p.stage_command(root, plan, s, 0)[0] for s in plan['stages'] if s['stage'] == 'rollout'}
    assert '--cuda-graphs' in cmds['vla_adapter'] and '--cuda-graphs' not in cmds['openvla']
