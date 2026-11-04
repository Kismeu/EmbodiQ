"""A shared server: success-rate stages share GPUs; measurements need them alone and are retried."""
import time

import pytest

from embodiq import pipeline as p
from test_pipeline import config, fake_bind, fake_worker


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)


def test_rollouts_run_next_to_other_users_but_measurements_wait(tmp_path, backend, monkeypatch):
    others = {'busy': True}
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [4242] if others['busy'] else [])
    monkeypatch.setattr(p, 'gpu_free_gib', lambda gpu: 30.0)
    started = []

    def worker(cmd, env, log, **kwargs):
        kind = 'rollout' if 'embodiq.entry.evaluate' in cmd else 'resource' if 'run_resource_bench.py' in cmd[1] else 'report'
        started.append((kind, others['busy'], kwargs.get('gpu')))
        if kind == 'rollout' and sum(k == 'rollout' for k, *_ in started) == 2:
            others['busy'] = False   # the other user leaves while the second rollout runs
        code = fake_worker(cmd, env, log, **kwargs)
        if kind == 'rollout' and started[-1][1]:   # the evaluator records that it shared the GPU
            import json
            from pathlib import Path
            for f in Path(cmd[cmd.index('--out') + 1]).rglob('*_results.json'):
                d = json.loads(f.read_text())
                d['run']['contended'] = True
                f.write_text(json.dumps(d))
        return code
    monkeypatch.setattr(p, 'run_child', worker)
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, wait_seconds=30) == 0
    rollouts = [s for s in started if s[0] == 'rollout']
    assert rollouts[0][1] is True and rollouts[0][2] is None      # shared: started, no contention guard
    assert all(not busy and gpu == 0 for kind, busy, gpu in started if kind == 'resource')  # alone, guarded
    state = p.read(root / 'run.json')
    first = next(s for s in state['jobs'] if s['stage'] == 'rollout')
    assert first['shards'][0].get('shared_gpu') is True
    caveats = p.read(root / 'report/report.json')['caveats']
    assert any('共用过显卡' in c and 'openvla/fp16/libero_spatial' in c for c in caveats)


def test_too_little_free_memory_keeps_a_stage_waiting(tmp_path, backend, monkeypatch):
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [4242])
    monkeypatch.setattr(p, 'gpu_free_gib', lambda gpu: 3.0)
    monkeypatch.setattr(p, 'run_child', lambda *a, **k: pytest.fail('started without memory'))
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, wait_seconds=0) == 2
    assert 'GiB free' in p.read(root / 'run.json')['reasons'][0] or 'gpu_busy' in p.read(root / 'run.json')['reasons'][0]


def test_measurement_stopped_by_another_process_is_run_again(tmp_path, backend, monkeypatch):
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    calls = {'resource': 0}

    def worker(cmd, env, log, **kwargs):
        if 'run_resource_bench.py' in cmd[1]:
            calls['resource'] += 1
            if calls['resource'] == 1:
                raise RuntimeError('GPU contention during execution: [4242]')
        return fake_worker(cmd, env, log, **kwargs)
    monkeypatch.setattr(p, 'run_child', worker)
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root) == 0
    stage = next(s for s in p.read(root / 'run.json')['jobs'] if s['job_id'] == 'resource.openvla.fp16')
    assert stage['status'] == 'complete' and len(stage['retries']) == 1 and 'measurement' in stage['retries'][0]['why']


def test_out_of_memory_next_to_others_is_retried_but_real_failures_are_not(tmp_path, backend, monkeypatch):
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    tries = {'n': 0}

    def worker(cmd, env, log, **kwargs):
        if 'embodiq.entry.evaluate' in cmd and '--quant' in cmd and cmd[cmd.index('--quant') + 1] == 'rtn':
            tries['n'] += 1
            if tries['n'] == 1:
                with open(log, 'a') as f:
                    f.write('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n')
                return 1
        return fake_worker(cmd, env, log, **kwargs)
    monkeypatch.setattr(p, 'run_child', worker)
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root) == 0 and tries['n'] == 2

    (tmp_path / 'b').mkdir()
    root2, _ = p.create_pipeline(config(tmp_path / 'b'), tmp_path / 'runs2')
    monkeypatch.setattr(p, 'run_child', lambda cmd, env, log, **k: 1 if 'embodiq.entry.evaluate' in cmd else 0)
    assert p.execute_pipeline(root2) == 1    # an ordinary crash still fails the run
