"""runtime.deterministic: reaches every evaluator and the resource bench, and the report checks it."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from embodiq import pipeline as p
from test_pipeline import backend, config, fake_worker  # noqa: F401  (backend is a fixture)


def deterministic_worker(cmd, env, log, **kwargs):
    """The fake worker, recording the mode each child was asked for."""
    code = fake_worker(cmd, env, log, **kwargs)
    on = '--deterministic' in cmd or 'run_resource_bench.py' in ' '.join(cmd) and any(
        j.get('deterministic') for j in p.read(cmd[cmd.index('--job-plan') + 1])['jobs'])
    if 'embodiq.entry.evaluate' in cmd:
        out = Path(cmd[cmd.index('--out') + 1])
        for path in out.rglob('*_results.json'):
            d = p.read(path)
            d['run'].setdefault('versions', {})['determinism'] = {'deterministic': on}
            path.write_text(json.dumps(d))
    elif 'run_resource_bench.py' in ' '.join(cmd):
        out = Path(cmd[cmd.index('--out') + 1])
        d = p.read(out)
        d['determinism'] = {'deterministic': on}
        out.write_text(json.dumps(d))
    return code


def test_config_marks_every_job_and_the_evaluator_command(tmp_path):
    cfg = config(tmp_path)
    cfg['runtime']['deterministic'] = True
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    plan = p.read(root / 'plan.json')
    assert all(j.get('deterministic') for j in plan['jobs'])
    rollout = next(s for s in plan['stages'] if s['stage'] == 'rollout')
    assert '--deterministic' in p.stage_command(root, plan, rollout, 0)[0]


def test_invalid_value_is_rejected(tmp_path):
    from embodiq.config import validate_config
    cfg = config(tmp_path)
    cfg['runtime']['deterministic'] = 'yes'
    assert any('runtime.deterministic' in e for e in validate_config(cfg))


def test_report_admits_matching_results_and_names_the_mode(tmp_path, backend, monkeypatch):
    monkeypatch.setattr(p, 'run_child', deterministic_worker)
    cfg = config(tmp_path)
    cfg['runtime']['deterministic'] = True
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    assert p.execute_pipeline(root) == 0
    doc = p.read(root / 'report/report.json')
    assert any('确定性模式' in c for c in doc['caveats'])


def test_report_rejects_results_that_ran_in_another_mode(tmp_path, backend, monkeypatch):
    def ignores_the_flag(cmd, env, log, **kwargs):
        return deterministic_worker([c for c in cmd if c != '--deterministic'], env, log, **kwargs)
    monkeypatch.setattr(p, 'run_child', ignores_the_flag)
    cfg = config(tmp_path)
    cfg['runtime']['deterministic'] = True
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    assert p.execute_pipeline(root) != 0
    assert not (root / 'report/report.json').exists()
    errors = [str(j.get('error')) for j in p.read(root / 'run.json')['jobs']]
    assert any('deterministic mode differs from the plan' in e for e in errors)


def test_plain_runs_need_no_record_of_the_mode(tmp_path, backend):
    """Results written before the option existed carry no determinism field: that is plain mode."""
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root) == 0
    assert not any('确定性模式' in c for c in p.read(root / 'report/report.json')['caveats'])


def test_enable_switches_torch_to_deterministic_algorithms():
    pytest.importorskip('torch')
    code = ("import os; os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)\n"
            "from embodiq.core import determinism\n"
            "print(determinism.state()['deterministic'], determinism.enable())")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120,
                         env={**__import__('os').environ, 'PYTHONPATH': str(p.ROOT / 'src')})
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.split()[0] == 'False'
    assert "'deterministic': True" in out.stdout and ':4096:8' in out.stdout
