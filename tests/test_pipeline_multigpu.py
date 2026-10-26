"""Several GPUs for one run: stages in parallel, rollouts split by task, measurements alone."""
import threading
import time

import pytest

from embodiq import pipeline as p
from test_pipeline import config, fake_bind, fake_worker, write


class Tracker:
    """fake_worker that takes a little time and records what ran next to what."""

    def __init__(self, delay=.3):
        self.delay, self.mutex, self.running, self.events = delay, threading.Lock(), [], []

    def __call__(self, cmd, env, log, **kwargs):
        kind = ('report' if 'embodiq.pipeline_report' in cmd else
                'rollout' if 'embodiq.entry.evaluate' in cmd else 'resource')
        tasks = cmd[cmd.index('--tasks') + 1] if '--tasks' in cmd else None
        with self.mutex:
            self.running.append(kind)
            self.events.append((kind, kwargs.get('gpu'), tasks, tuple(self.running)))
        time.sleep(self.delay)
        try:
            return fake_worker(cmd, env, log, **kwargs)
        finally:
            with self.mutex:
                self.running.remove(kind)


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])


def test_rollouts_run_in_parallel_and_measurements_run_alone(tmp_path, backend, monkeypatch):
    tracker = Tracker()
    monkeypatch.setattr(p, 'run_child', tracker)
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1]) == 0
    rollouts = [e for e in tracker.events if e[0] == 'rollout']
    assert {e[1] for e in rollouts} == {0, 1}                     # fp16 and rtn on different GPUs
    assert any(e[3].count('rollout') == 2 for e in rollouts)      # ... at the same time
    assert all(e[3] == ('resource',) for e in tracker.events if e[0] == 'resource')
    state = p.read(root / 'run.json')
    assert state['phase'] == 'complete' and state['gpus'] == [0, 1]


def test_one_rollout_is_split_by_task_over_free_gpus(tmp_path, backend, monkeypatch):
    tracker = Tracker()
    monkeypatch.setattr(p, 'run_child', tracker)
    cfg = config(tmp_path)
    cfg['enabled_methods'] = ['fp16']
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1, 2]) == 0
    shards = [e for e in tracker.events if e[0] == 'rollout']
    assert sorted(e[1] for e in shards) == [0, 1, 2]
    tasks = [int(t) for e in shards for t in e[2].split(',')]
    assert sorted(tasks) == list(range(10))                       # disjoint and complete
    stage = next(s for s in p.read(root / 'run.json')['jobs'] if s['stage'] == 'rollout')
    assert len(stage['shards']) == 3 and len({s['log'] for s in stage['shards']}) == 3
    assert p.read(root / 'report/report.json')['n_episodes'] == 500


def test_resume_splits_only_unfinished_tasks(tmp_path):
    root, state = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    stage = next(s for s in p.read(root / 'plan.json')['stages'] if s['stage'] == 'rollout')
    job = stage['job']
    out = root / 'results' / job['quant'] / job['model'] / job['suite'] / job['suite']
    for t in range(7):
        write(out / f'gpu0_task{t}_results.json', {})
    assert p._shards(stage, root, 2) == [[7, 9], [8]]
    assert p._shards(stage, root, 5) == [[7], [8], [9]]           # never more shards than tasks
    assert p._shards(stage, root, 1) == [None]                    # one GPU: the evaluator skips done tasks


def test_a_failed_shard_stops_its_sibling(tmp_path, backend, monkeypatch):
    stopped = []

    def worker(cmd, env, log, *, stop, **kwargs):
        if 'embodiq.entry.evaluate' in cmd and '0' in cmd[cmd.index('--tasks') + 1].split(','):
            return 1
        while not stop():
            time.sleep(.05)
        stopped.append(cmd[cmd.index('--tasks') + 1])
        return 130
    monkeypatch.setattr(p, 'run_child', worker)
    cfg = config(tmp_path)
    cfg['enabled_methods'] = ['fp16']
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1]) == 1
    state = p.read(root / 'run.json')
    assert state['phase'] == 'failed' and len(stopped) == 1
    stage = next(s for s in state['jobs'] if s['stage'] == 'rollout')
    assert stage['status'] == 'failed' and stage['returncode'] == 1


def test_busy_gpus_are_skipped_and_free_ones_used(tmp_path, backend, monkeypatch):
    tracker = Tracker(delay=0)
    monkeypatch.setattr(p, 'run_child', tracker)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [4242] if gpu == 0 else [])
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1]) == 0
    assert {e[1] for e in tracker.events if e[0] != 'report'} == {1}
