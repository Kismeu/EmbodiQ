"""AWQ in the one-command pipeline: generated artifacts for VLA-Adapter, provided ones otherwise."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from embodiq import pipeline as p
from embodiq import pipeline_report as r
from embodiq.web.server import stage_progress
from test_pipeline import fake_bind, fake_worker, write

SCOPES = ['action_head', 'llm', 'projector', 'vision_dino', 'vision_siglip']


def adapter_config(tmp_path, methods=('fp16', 'awq')):
    cfg = p.prepare_config(p.ROOT / 'configs/stage_fp16_rtn.json', models=['vla_adapter'],
                           methods=list(methods), suites=['libero_goal'])
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'weights')
    repo = tmp_path / 'repo'
    repo.mkdir()
    cfg['models']['vla_adapter'].update(checkpoint=str(checkpoint), repo_root=str(repo))
    return cfg


def test_provided_artifact_is_required_for_models_without_a_generator(tmp_path):
    cfg = json.loads((p.ROOT / 'configs/stage_fp16_rtn.json').read_text())
    cfg['quantization']['awq']['generate'] = ['vla_adapter']  # FastWAM's generation switched off
    path = tmp_path / 'cfg.json'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='FastWAM 的 AWQ 需要事先生成的量化参数文件'):
        p.prepare_config(path, models=['fastwam'], methods=['awq'], suites=['libero_spatial'])
    for model in ('vla_adapter', 'openvla', 'fastwam'):
        assert p.prepare_config(p.ROOT / 'configs/stage_fp16_rtn.json', models=[model],
                                methods=['awq'], suites=['libero_goal'])


def test_generated_artifact_gets_a_quantize_stage_before_its_rollout(tmp_path):
    root, state = p.create_pipeline(adapter_config(tmp_path), tmp_path / 'runs')
    ids = [s['job_id'] for s in state['jobs']]
    q, roll = 'quantize.vla_adapter.awq.libero_goal', 'rollout.vla_adapter.awq.libero_goal'
    assert ids.index(q) < ids.index(roll)
    assert next(s for s in state['jobs'] if s['job_id'] == roll)['depends_on'] == [q]
    plan = p.read(root / 'plan.json')
    job = next(j for j in plan['jobs'] if j['quant'] == 'awq')
    assert job['artifact'] == str(root / 'artifacts/awq/vla_adapter/libero_goal.pt')
    cmd, env = p.stage_command(root, plan, next(s for s in plan['stages'] if s['job_id'] == q), 0)
    assert cmd[1].endswith('tools/generate_awq_reference.py')
    assert cmd[cmd.index('--out') + 1] == job['artifact'] and '--cache' in cmd
    assert cmd[cmd.index('--scopes') + 1].split(',') == job['scopes']
    assert env['CUDA_VISIBLE_DEVICES'] == '0'
    assert not [x for x in p.preflight_job(job) if 'artifact' in x]  # produced later, not missing


def awq_worker(cmd, env, log, **kwargs):
    """fake_worker plus the generator, and the artifact provenance real AWQ runs record."""
    def arg(k):
        return cmd[cmd.index(k) + 1]
    if cmd[1].endswith('generate_awq_reference.py'):
        out = Path(arg('--out'))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b'artifact')
        write(out.with_name(out.name + '.json'), {
            'artifact_sha256': hashlib.sha256(b'artifact').hexdigest(), 'method': 'awq',
            'model_family': arg('--model'), 'suite': arg('--suite'), 'identity': 'x'})
        return 0
    code = fake_worker(cmd, env, log, **kwargs)
    if 'embodiq.pipeline_report' in cmd:
        return code
    model, method = arg('--model'), arg('--quant')
    plan = p.read(arg('--job-plan')) if '--job-plan' in cmd else None
    def patch(d, job):
        d['policy'].update(family=model, checkpoint=job['checkpoint'])
        if method != 'fp16':
            d['quant']['scope'] = SCOPES
        if method == 'awq':
            d['quant'].update(implementation='awq_reference_port_v2', implementation_version='1')
            d['quant']['artifact'] = {
                'artifact_sha256': p.digest(job['artifact']), 'formal': True, 'validation_only': False,
                'method': 'awq', 'model_family': model, 'suite': job['suite'], 'scope': SCOPES, 'n_layers': 568,
                'implementation': 'awq_reference_port_v2', 'implementation_version': '1',
                'producer_code_sha256': 'a' * 64, 'source_checkpoint_sha256': 'b' * 64,
                'calibration': {'manifest_sha256': 'c' * 64, 'n_calibration': 128}}
    if 'embodiq.entry.evaluate' in cmd:
        job = {'checkpoint': arg('--checkpoint'), 'suite': arg('--suite'),
               'artifact': arg('--quant-artifact') if method == 'awq' else None}
        for f in (Path(arg('--out')) / arg('--suite')).glob('*_results.json'):
            d = p.read(f)
            patch(d, job)
            write(f, d)
    else:
        d = p.read(arg('--out'))
        for suite, b in d['suites'].items():
            job = next(j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (model, method, suite))
            patch(b, job)
        write(Path(arg('--out')), d)
    return code


@pytest.fixture
def awq_backend(monkeypatch):
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    monkeypatch.setattr(p, 'run_child', awq_worker)


def test_awq_runs_end_to_end_and_reports_as_a_method(tmp_path, awq_backend, monkeypatch):
    root, _ = p.create_pipeline(adapter_config(tmp_path), tmp_path / 'runs')
    assert p.execute_pipeline(root) == 0
    doc = p.read(root / 'report/report.json')
    assert doc['complete'] and {a['method'] for a in doc['aggregates']} == {'fp16', 'awq'}
    assert doc['pending_methods'] == ['hsa'] and any('llm-awq' in c for c in doc['caveats'])
    assert '| AWQ |' in (root / 'report/report.md').read_text()
    monkeypatch.setattr(p, 'run_child', lambda *a, **k: pytest.fail('completed stage reran'))
    assert p.execute_pipeline(root, resume=True) == 0


def test_rollout_with_another_artifact_is_rejected(tmp_path, awq_backend, monkeypatch):
    root, _ = p.create_pipeline(adapter_config(tmp_path, methods=('awq',)), tmp_path / 'runs')
    def swapped(cmd, env, log, **kwargs):
        code = awq_worker(cmd, env, log, **kwargs)
        if cmd[1].endswith('generate_awq_reference.py'):
            return code
        for f in (root / 'results').rglob('*_results.json'):
            d = p.read(f)
            d['quant']['artifact']['artifact_sha256'] = '0' * 64
            write(f, d)
        return code
    monkeypatch.setattr(p, 'run_child', swapped)
    assert p.execute_pipeline(root) == 2
    stage = next(s for s in p.read(root / 'run.json')['jobs'] if s['job_id'].startswith('rollout.'))
    assert 'artifact mismatch' in stage['error']


def test_quantize_stage_rejects_artifact_not_matching_its_sidecar(tmp_path):
    out = tmp_path / 'a.pt'
    out.write_bytes(b'artifact')
    job = {'artifact': str(out), 'quant': 'awq', 'model': 'vla_adapter', 'suite': 'libero_goal'}
    meta = {'artifact_sha256': hashlib.sha256(b'artifact').hexdigest(), 'method': 'awq',
            'model_family': 'vla_adapter', 'suite': 'libero_goal'}
    write(tmp_path / 'a.pt.json', meta)
    assert r.validate_quantize(tmp_path, {}, job) == [out, tmp_path / 'a.pt.json']
    out.write_bytes(b'changed')
    with pytest.raises(ValueError, match='sidecar'):
        r.validate_quantize(tmp_path, {}, job)
    out.write_bytes(b'artifact')
    write(tmp_path / 'a.pt.json', dict(meta, suite='libero_10'))
    with pytest.raises(ValueError, match='another model/suite'):
        r.validate_quantize(tmp_path, {}, job)


@pytest.mark.parametrize('text,expected', [
    ('', {'state': 'loading'}),
    ('  captured 32/128\n', {'state': 'calibrating', 'done': 32, 'total': 128}),
    ('  captured 128/128\n  searched 25/372 groups (167s)\n', {'state': 'searching', 'done': 25, 'total': 372}),
    ('reused /cache/x.pt (identity abc)\n', {'state': 'reused'}),
])
def test_quantize_progress_is_read_from_the_generator_log(tmp_path, text, expected):
    log = tmp_path / 'q.log'
    log.write_text(text)
    out = stage_progress({'stage': 'quantize', 'log': str(log), 'started': 100}, None, now=105)
    assert {k: out[k] for k in expected} == expected and out['elapsed_s'] == 5


def generator():
    spec = importlib.util.spec_from_file_location('generate_awq_reference', p.ROOT / 'tools/generate_awq_reference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generator_reuses_cached_identity_and_rerun_is_a_no_op(tmp_path, capsys):
    g = generator()
    obs = tmp_path / 'obs'
    for t in range(10):
        write(obs / 'libero_goal' / f'task{t}' / 'manifest.json', {'observations': []})
    ckpt = tmp_path / 'ckpt'
    ckpt.mkdir()
    (ckpt / 'model.safetensors').write_bytes(b'w')
    argv = ['--suite', 'libero_goal', '--checkpoint', str(ckpt), '--repo-root', str(tmp_path),
            '--observations', str(obs), '--cache', str(tmp_path / 'cache')]
    manifests = [obs / 'libero_goal' / f'task{t}' / 'manifest.json' for t in range(10)]
    import argparse
    args = argparse.Namespace(model='vla_adapter', suite='libero_goal', checkpoint=ckpt, samples=128,
                              clip_rows=1024, scopes='llm,vision_dino,vision_siglip,projector,action_head')
    identity = g.compute_identity(args, manifests)[0]
    source = tmp_path / 'built.pt'
    source.write_bytes(b'x')
    g.publish(source, tmp_path / 'cache' / 'vla_adapter' / 'libero_goal' / f'{identity}.pt',
              {'identity': identity, 'artifact_sha256': g.sha_file(source)})
    out = tmp_path / 'run' / 'a.pt'
    assert g.main(argv + ['--out', str(out)]) == 0 and 'reused' in capsys.readouterr().out
    assert out.read_bytes() == b'x' and json.loads(out.with_name('a.pt.json').read_text())['identity'] == identity
    assert g.main(argv + ['--out', str(out)]) == 0 and 'up to date' in capsys.readouterr().out
    out.write_bytes(b'tampered')
    with pytest.raises(SystemExit):  # an existing --out that does not match is never overwritten
        g.main(argv + ['--out', str(out)])


def test_publish_from_a_build_file_next_to_the_output(tmp_path):
    # the generator builds next to --out; publish() must not reuse that file as its temp copy
    g = generator()
    out = tmp_path / 'libero_goal.pt'
    build = out.with_name(f'.{out.name}.{__import__("os").getpid()}.build')
    build.write_bytes(b'artifact')
    g.publish(build, out, {'identity': 'i', 'artifact_sha256': g.sha_file(build)})
    assert out.read_bytes() == b'artifact' and g.matches(out, 'i')


def test_identity_covers_a_single_file_checkpoint(tmp_path):
    import argparse
    g = generator()
    ckpt = tmp_path / 'model.pt'
    ckpt.write_bytes(b'w1')
    args = argparse.Namespace(model='fastwam', suite='libero_goal', checkpoint=ckpt, samples=128, clip_rows=1024,
                              scopes='video_dit,action_dit', dataset_stats=None)
    first = g.compute_identity(args, [])[0]
    ckpt.write_bytes(b'w2')
    assert g.compute_identity(args, [])[0] != first
    with pytest.raises(ValueError):
        g.compute_identity(argparse.Namespace(**{**vars(args), 'checkpoint': tmp_path / 'empty'}), [])
