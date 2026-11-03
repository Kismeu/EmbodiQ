"""Mixed precision (rtn_mixed) in the one-command pipeline: a select stage, then rollouts bound to its keep list."""
import hashlib
import json
from pathlib import Path

import pytest

from embodiq import pipeline as p
from embodiq import pipeline_report as r
from embodiq.core.admission import condition_identity
from embodiq.web.server import stage_progress
from test_pipeline import fake_bind, fake_worker, write

SCOPES = ['action_head', 'llm', 'projector', 'vision_dino', 'vision_siglip']


def adapter_config(tmp_path, methods=('fp16', 'rtn_mixed')):
    cfg = p.prepare_config(p.ROOT / 'configs/stage_fp16_rtn.json', models=['vla_adapter'],
                           methods=list(methods), suites=['libero_goal'])
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'weights')
    repo = tmp_path / 'repo'
    repo.mkdir()
    cfg['models']['vla_adapter'].update(checkpoint=str(checkpoint), repo_root=str(repo))
    return cfg


def test_select_stage_precedes_the_rollout_and_feeds_it_the_keep_list(tmp_path):
    root, state = p.create_pipeline(adapter_config(tmp_path), tmp_path / 'runs')
    ids = [s['job_id'] for s in state['jobs']]
    sel, roll = 'select.vla_adapter.rtn_mixed.libero_goal', 'rollout.vla_adapter.rtn_mixed.libero_goal'
    assert ids.index(sel) < ids.index(roll)
    assert next(s for s in state['jobs'] if s['job_id'] == roll)['depends_on'] == [sel]
    plan = p.read(root / 'plan.json')
    job = next(j for j in plan['jobs'] if j['quant'] == 'rtn_mixed')
    assert job['keep_file'] == str(root / 'artifacts/keep_bf16/vla_adapter/libero_goal.json') and job['keep_budget'] == .02
    cmd, _ = p.stage_command(root, plan, next(s for s in plan['stages'] if s['job_id'] == sel), 0)
    assert cmd[1].endswith('tools/layer_sensitivity.py') and cmd[cmd.index('--out') + 1] == job['keep_file']
    assert cmd[cmd.index('--exclude-inputs') + 1] == str(root / 'resource_bench/inputs_v1.json')
    roll_cmd, _ = p.stage_command(root, plan, next(s for s in plan['stages'] if s['job_id'] == roll), 0)
    assert roll_cmd[roll_cmd.index('--quant') + 1] == 'rtn_mixed'
    assert roll_cmd[roll_cmd.index('--keep-bf16') + 1] == job['keep_file']


def mixed_worker(cmd, env, log, **kwargs):
    """fake_worker plus the selection tool, and the provenance real rtn_mixed runs record."""
    def arg(k):
        return cmd[cmd.index(k) + 1]
    if cmd[1].endswith('layer_sensitivity.py'):
        out = Path(arg('--out'))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({'keep_bf16': ['a.b'], 'budget': .02}))
        write(out.with_name(out.name + '.json'), {
            'artifact_sha256': hashlib.sha256(out.read_bytes()).hexdigest(), 'method': 'rtn_mixed',
            'model_family': arg('--model'), 'suite': arg('--suite'), 'identity': 'x'})
        return 0
    code = fake_worker(cmd, env, log, **kwargs)
    if 'embodiq.pipeline_report' in cmd:
        return code
    model, method = arg('--model'), arg('--quant')

    def patch(q, keep_file):
        if method != 'fp16':
            q['scope'] = SCOPES
        if method == 'rtn_mixed':
            q.update(keep_selection={'sha256': p.digest(keep_file), 'budget': .02, 'n_layers': 1},
                     base_spec_hash=q['spec_hash'], spec_hash='mixed')
    if 'embodiq.entry.evaluate' in cmd:
        for f in (Path(arg('--out')) / arg('--suite')).glob('*_results.json'):
            d = p.read(f)
            d['policy'].update(family=model)
            patch(d['quant'], arg('--keep-bf16') if method == 'rtn_mixed' else None)
            write(f, d)
    else:
        plan = p.read(arg('--job-plan'))
        d = p.read(arg('--out'))
        for suite, b in d['suites'].items():
            job = next(j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (model, method, suite))
            b['policy'].update(family=model)
            patch(b['quant'], job.get('keep_file'))
        write(Path(arg('--out')), d)
    return code


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    monkeypatch.setattr(p, 'run_child', mixed_worker)


def test_rtn_mixed_runs_end_to_end_and_reports_as_its_own_method(tmp_path, backend):
    root, _ = p.create_pipeline(adapter_config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root) == 0, p.read(root / 'run.json').get('reasons')
    doc = p.read(root / 'report/report.json')
    assert doc['complete'] and {a['method'] for a in doc['aggregates']} == {'fp16', 'rtn_mixed'}
    assert any('敏感层' in c for c in doc['caveats'])
    assert '| RTN+敏感层bf16 |' in (root / 'report/report.md').read_text()


def test_rollout_with_another_keep_list_is_rejected(tmp_path, backend, monkeypatch):
    root, _ = p.create_pipeline(adapter_config(tmp_path, methods=('rtn_mixed',)), tmp_path / 'runs')

    def swapped(cmd, env, log, **kwargs):
        code = mixed_worker(cmd, env, log, **kwargs)
        if 'embodiq.entry.evaluate' in cmd:
            for f in (root / 'results').rglob('*_results.json'):
                d = p.read(f)
                d['quant']['keep_selection']['sha256'] = '0' * 64
                write(f, d)
        return code
    monkeypatch.setattr(p, 'run_child', swapped)
    assert p.execute_pipeline(root) == 2
    stage = next(s for s in p.read(root / 'run.json')['jobs'] if s['job_id'].startswith('rollout.'))
    assert 'keep list mismatch' in stage['error']


def test_one_condition_across_suites_although_keep_lists_differ():
    policy = {'family': 'vla_adapter'}
    a = {'method': 'rtn_mixed', 'spec_hash': 'aaa', 'base_spec_hash': '5ef2ddd0', 'keep_selection': {'budget': .02}}
    b = dict(a, spec_hash='bbb')
    assert condition_identity(policy, a) == condition_identity(policy, b)
    assert condition_identity(policy, a) != condition_identity(policy, dict(a, keep_selection={'budget': .05}))
    plain = {'method': 'rtn', 'spec_hash': '5ef2ddd0'}
    assert condition_identity(policy, plain) == condition_identity(policy, dict(plain))   # unchanged for plain runs


def test_budget_is_validated():
    cfg = json.loads((p.ROOT / 'configs/stage_fp16_rtn.json').read_text())
    from embodiq.config import validate_config
    cfg['enabled_methods'] = ['rtn_mixed']
    cfg['quantization']['rtn_mixed']['budget'] = .5
    assert any('budget' in e for e in validate_config(cfg))


@pytest.mark.parametrize('text,expected', [
    ('', {'state': 'loading'}),
    ('400 units over 568 int4 layers; 30 frames\n  25/400 units (180s)\n', {'state': 'selecting', 'done': 25, 'total': 400}),
    ('reused /cache/x.json (identity abc)\n', {'state': 'reused'}),
])
def test_select_progress_is_read_from_the_tool_log(tmp_path, text, expected):
    log = tmp_path / 's.log'
    log.write_text(text)
    out = stage_progress({'stage': 'select', 'log': str(log), 'started': 100}, None, now=105)
    assert {k: out[k] for k in expected} == expected


def test_cli_accepts_every_registered_method():
    from embodiq.config import METHODS
    from embodiq.ctl.cli import _parser
    for command in (['launch', 'x.json', '--methods'], ['rescue', 'run', '--model', 'vla_adapter', '--suite', 'libero_goal', '--method']):
        for method in sorted(METHODS - ({'fp16'} if command[0] == 'rescue' else set())):
            _parser().parse_args(command + [method])


def test_cli_launch_records_a_run_name(tmp_path, backend, monkeypatch):
    from embodiq.ctl.cli import main
    cfg = adapter_config(tmp_path, methods=('fp16',))
    path = tmp_path / 'cfg.json'
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(p, 'execute_pipeline', lambda *a, **k: 0)
    assert main(['launch', str(path), '--name', '预算 1% · 任务目标', '--out-root', str(tmp_path / 'runs')]) == 0
    (run,) = (tmp_path / 'runs').iterdir()
    assert p.read(run / 'meta.json') == {'name': '预算 1% · 任务目标'}
    with pytest.raises(SystemExit):
        main(['launch', str(path), '--name', 'x' * 61, '--out-root', str(tmp_path / 'runs2')])
    assert not (tmp_path / 'runs2').exists()
