"""Resuming a run after its source code changed: opt-in, completed stages kept, the rest redone."""
import hashlib
import json

import pytest

from embodiq import pipeline as p
from test_pipeline import config, fake_bind, fake_worker, write
from test_web import app  # noqa: F401  (fixture)


def bound_run(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    resource = tmp_path / 'inputs.json'
    write(resource, {'tasks': [], 'manifest_sha256': hashlib.sha256(b'[]').hexdigest()})
    cfg['resource']['fixed_input_manifest'] = str(resource)
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    plan = p.read(root / 'plan.json')
    frozen = tmp_path / 'episodes.json'
    write(frozen, {'tasks': []})
    plan['episode_source'] = str(frozen)
    code = tmp_path / 'code'
    (code / 'evaluate.py').parent.mkdir()
    (code / 'evaluate.py').write_text('v1')
    monkeypatch.setattr(p, '_source_files', lambda plan: {code / 'evaluate.py'})
    monkeypatch.setattr(p, '_code_roots', lambda plan: [code])
    return root, plan, code


def test_code_change_needs_explicit_acceptance_and_is_archived(tmp_path, monkeypatch):
    root, plan, code = bound_run(tmp_path, monkeypatch)
    first = p.bind_inputs(root, plan)
    (code / 'evaluate.py').write_text('v2')
    with pytest.raises(ValueError, match=p.CODE_CHANGED):
        p.bind_inputs(root, plan)
    seen = []
    second = p.bind_inputs(root, plan, accept_code_change=True, on_code_change=seen.append)
    assert second != first and seen[0]['previous'] == first
    assert seen[0]['changed_files'] == [str(code / 'evaluate.py')]
    assert (root / 'input_identity_history' / f'{first}.json').is_file()


def test_changed_weights_are_refused_even_when_code_changes_are_accepted(tmp_path, monkeypatch):
    root, plan, code = bound_run(tmp_path, monkeypatch)
    p.bind_inputs(root, plan)
    (tmp_path / 'checkpoint/model.bin').write_bytes(b'changed')
    (code / 'evaluate.py').write_text('v2')
    with pytest.raises(ValueError, match='inputs or environments changed'):
        p.bind_inputs(root, plan, accept_code_change=True)


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])


def test_resume_with_new_code_keeps_completed_stages_and_redoes_the_rest(tmp_path, backend, monkeypatch):
    code = {'version': 1}

    def binder(root, plan, *, accept_code_change=False, on_code_change=None, **kwargs):
        # like the real binder: check before writing, so a refused resume changes nothing
        previous = p.read(root / 'input_identity.json') if (root / 'input_identity.json').exists() else {}
        if previous.get('code') not in (None, code['version']):
            if not accept_code_change:
                raise ValueError(f'{p.CODE_CHANGED}: 1 source files changed')
            on_code_change({'previous': 'a' * 64, 'changed_files': ['src/x.py']})
        fake_bind(root, plan)
        identity = p.read(root / 'input_identity.json')
        write(root / 'input_identity.json', dict(identity, code=code['version']))
        return p.digest(root / 'input_identity.json')
    monkeypatch.setattr(p, 'bind_inputs', binder)
    ran = []

    def worker(cmd, env, log, **kwargs):
        if 'embodiq.entry.evaluate' in cmd and 'rtn' in cmd and code['version'] == 1:
            out = cmd[cmd.index('--out') + 1]
            write(p.Path(out) / 'partial.json', {'made_by': 'old code'})
            return 1  # rtn fails under the old code, after fp16 finished
        ran.append(cmd[cmd.index('--quant') + 1] if '--quant' in cmd else 'report')
        return fake_worker(cmd, env, log, **kwargs)
    monkeypatch.setattr(p, 'run_child', worker)
    root, _ = p.create_pipeline(config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root) == 1
    code['version'] = 2
    assert p.execute_pipeline(root, resume=True) == 2  # refused without the opt-in
    assert any(p.CODE_CHANGED in r for r in p.read(root / 'run.json')['reasons'])
    ran.clear()
    assert p.execute_pipeline(root, resume=True, accept_code_change=True) == 0
    state = p.read(root / 'run.json')
    assert 'fp16' not in ran[:1] and ran[0] == 'rtn'                 # fp16 rollout kept, not rerun
    change = state['code_changes'][0]
    assert 'rollout.openvla.fp16.libero_spatial' in change['kept']
    assert 'rollout.openvla.rtn.libero_spatial' in change['redone']
    aside = p.Path(change['superseded'])
    assert json.loads(next(aside.rglob('partial.json')).read_text()) == {'made_by': 'old code'}
    assert not list((root / 'results' / 'rtn').rglob('partial.json'))
    report = p.read(root / 'report/report.json')
    assert report['complete'] and any('更新过代码' in c for c in report['caveats'])


def test_web_resume_passes_the_opt_in_to_the_worker(app, monkeypatch):
    from embodiq.web.server import APIError
    root, _ = p.create_pipeline(p.prepare_config(app.config), app.root)
    calls = []
    monkeypatch.setattr(app, 'start', lambda path, gpus, wait, **kw: calls.append(kw))
    app.resume(root.name, {'gpu': 0, 'wait_seconds': 0, 'accept_code_change': True})
    app.resume(root.name, {'gpu': 0, 'wait_seconds': 0})
    assert calls == [{'resume': True, 'accept_code_change': True}, {'resume': True, 'accept_code_change': False}]
    with pytest.raises(APIError):
        app.resume(root.name, {'accept_code_change': 'yes'})
