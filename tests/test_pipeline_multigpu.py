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
            self.events.append((kind, int(env['CUDA_VISIBLE_DEVICES']), tasks, tuple(self.running)))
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
    monkeypatch.setattr(p, 'gpu_free_gib', lambda gpu: 40.0)   # never ask the real GPUs


def test_rollouts_run_in_parallel_and_measurements_run_alone(tmp_path, backend, monkeypatch):
    tracker = Tracker()
    monkeypatch.setattr(p, 'run_child', claiming(tracker))
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1]) == 0
    rollouts = [e for e in tracker.events if e[0] == 'rollout']
    assert {e[1] for e in rollouts} == {0, 1}                     # fp16 and rtn on different GPUs
    assert any(e[3].count('rollout') == 2 for e in rollouts)      # ... at the same time
    assert all(e[3] == ('resource',) for e in tracker.events if e[0] == 'resource')
    state = p.read(root / 'run.json')
    assert state['phase'] == 'complete' and state['gpus'] == [0, 1]


def claiming(worker):
    """Like the evaluator with --claim-tasks: run each listed task unless claimed or done."""
    import fcntl
    from pathlib import Path

    def run(cmd, env, log, **kwargs):
        if 'embodiq.entry.evaluate' not in cmd or '--claim-tasks' not in cmd:
            return worker(cmd, env, log, **kwargs)
        out, suite = Path(cmd[cmd.index('--out') + 1]), cmd[cmd.index('--suite') + 1]
        i = cmd.index('--tasks')
        for t in cmd[i + 1].split(','):
            claim = out / suite / f'.task{t}.claim'
            claim.parent.mkdir(parents=True, exist_ok=True)
            with claim.open('a') as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (out / suite / f'gpu0_task{t}_results.json').exists():
                    continue
                code = worker(cmd[:i + 1] + [t] + cmd[i + 2:], env, log, **kwargs)
                if code:
                    return code
        return 0
    return run


def test_one_rollout_is_split_by_task_over_free_gpus(tmp_path, backend, monkeypatch):
    tracker = Tracker(delay=.05)
    monkeypatch.setattr(p, 'run_child', claiming(tracker))
    cfg = config(tmp_path)
    cfg['enabled_methods'] = ['fp16']
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1, 2]) == 0
    runs = [e for e in tracker.events if e[0] == 'rollout']
    assert sorted(int(e[2]) for e in runs) == list(range(10))     # every task exactly once
    assert len({e[1] for e in runs}) >= 2                           # shared between GPUs
    stage = next(s for s in p.read(root / 'run.json')['jobs'] if s['stage'] == 'rollout')
    assert len(stage['shards']) == 3 and len({s['log'] for s in stage['shards']}) == 3
    assert p.read(root / 'report/report.json')['n_episodes'] == 500


def test_a_failed_shard_stops_its_sibling(tmp_path, backend, monkeypatch):
    stopped = []

    def worker(cmd, env, log, *, stop, **kwargs):
        if 'embodiq.entry.evaluate' in cmd and cmd[cmd.index('--tasks') + 1].startswith('0,'):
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
    monkeypatch.setattr(p, 'run_child', claiming(tracker))
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [4242] if gpu == 0 else [])
    monkeypatch.setattr(p, 'gpu_free_gib', lambda gpu: 2.0 if gpu == 0 else 40.0)   # GPU 0: someone else's, full
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1]) == 0
    assert {e[1] for e in tracker.events if e[0] != 'report'} == {1}


def test_claimed_tasks_are_run_once_across_evaluators(tmp_path):
    """Two evaluators with the same task list: each task is run by exactly one of them."""
    import subprocess
    import sys
    out = tmp_path / 'out'
    code = '''
import contextlib, fcntl, sys, time
from pathlib import Path
out, me = Path(sys.argv[1]), sys.argv[2]
for t in range(6):
    path = out / f".task{t}.claim"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        done = out / f"task{t}.done"
        if done.exists():
            continue
        time.sleep(.2)
        done.write_text(me)
'''
    procs = [subprocess.Popen([sys.executable, '-c', code, str(out), str(i)]) for i in range(2)]
    assert all(proc.wait(timeout=30) == 0 for proc in procs)
    owners = [(out / f'task{t}.done').read_text() for t in range(6)]
    assert len(owners) == 6 and set(owners) == {'0', '1'}     # all done, work shared


def test_claim_lock_in_the_evaluator_matches_the_test_protocol():
    from pathlib import Path
    src = (Path(p.ROOT) / 'src/embodiq/entry/run_adapter.py').read_text()
    assert 'f".task{task_id}.claim"' in src and 'LOCK_EX | fcntl.LOCK_NB' in src


def test_shards_rotate_the_unfinished_tasks(tmp_path):
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    stage = next(s for s in p.read(root / 'plan.json')['stages'] if s['stage'] == 'rollout')
    job = stage['job']
    out = root / 'results' / job['quant'] / job['model'] / job['suite'] / job['suite']
    for t in range(6):
        write(out / f'gpu0_task{t}_results.json', {})
    assert p._shards(stage, root, 2, True) == [[6, 7, 8, 9], [8, 9, 6, 7]]
    assert p._shards(stage, root, 9, True) == [[6, 7, 8, 9], [7, 8, 9, 6], [8, 9, 6, 7], [9, 6, 7, 8]]
    assert p._shards(stage, root, 1, False) == [None]


def test_a_gpu_that_frees_up_joins_a_running_rollout(tmp_path, backend, monkeypatch):
    """fp16 and rtn start on GPUs 0 and 1; fp16 is short, so GPU 0 then helps rtn."""
    events = []

    def worker(cmd, env, log, *, stop, gpu=None, **kwargs):
        if 'embodiq.entry.evaluate' not in cmd:
            return fake_worker(cmd, env, log, stop=stop, gpu=gpu, **kwargs)
        quant = cmd[cmd.index('--quant') + 1]
        events.append((quant, int(env['CUDA_VISIBLE_DEVICES']), cmd[cmd.index('--tasks') + 1]))
        time.sleep(.01 if quant == 'fp16' else .3)
        return fake_worker(cmd, env, log, stop=stop, gpu=gpu, **kwargs)
    monkeypatch.setattr(p, 'run_child', claiming(worker))
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root, gpus=[0, 1]) == 0
    rtn = [e for e in events if e[0] == 'rtn']
    assert {e[1] for e in rtn} == {0, 1}                            # GPU 0 joined after fp16
    assert sum(1 for e in events if e[0] == 'rtn') == 10           # each rtn task once
    stage = next(s for s in p.read(root / 'run.json')['jobs'] if s['job_id'].startswith('rollout.openvla.rtn'))
    assert len(stage['shards']) == 2
