"""tools/freeze_baseline.py: validated cells into one file, and what makes cells comparable."""
import importlib.util
import json
from pathlib import Path

import pytest

from embodiq import pipeline as p
from test_pipeline import backend, config  # noqa: F401  (fixture)
from test_web import app  # noqa: F401  (fixture)

spec_ = importlib.util.spec_from_file_location('freeze_baseline', p.ROOT / 'tools/freeze_baseline.py')
fb = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(fb)


@pytest.fixture(autouse=True)
def unhashed_inputs(monkeypatch):
    """The fake runs bind no real files; checkpoint identity is tested on its own below."""
    real = fb.checkpoint_identity
    monkeypatch.setattr(fb, 'checkpoint_identity', lambda identity, checkpoint: 'fake')
    return real


def finished_run(app):
    cfg = json.loads(Path(app.config).read_text())
    root, _ = p.create_pipeline(cfg, app.root)
    assert p.execute_pipeline(root) == 0
    plan = p.read(root / 'plan.json')
    return root.name, plan['jobs'][0]['model'], plan['jobs'][0]['suite']


def spec_for(run_id, model, suite, **methods):
    return {'schema': 'embodiq/baseline-spec/1', 'name': 't', 'runs_root': '',
            'cells': {f'{model}/{m}': {suite: run_id} for m in methods or ('fp16', 'rtn')}}


def test_freezes_cells_with_episodes_and_the_paired_delta(app, backend):  # noqa: F811
    run_id, model, suite = finished_run(app)
    doc = fb.freeze(spec_for(run_id, model, suite), app)
    assert doc['schema'] == fb.SCHEMA and doc['protocol'] == 'unified.v3'
    fp16, rtn = doc['rows']
    assert (fp16['method'], rtn['method']) == ('fp16', 'rtn')
    cell = rtn['suites'][suite]
    assert cell['run_id'] == run_id and len(cell['episodes']) == cell['n_episodes'] == 500
    assert cell['vs_fp16']['n'] == 500 and cell['vs_fp16']['delta_pts'] == 0
    assert 'vs_fp16' not in fp16['suites'][suite]
    assert fb.markdown(doc).count(f'`{run_id}`') == 2


def test_refuses_a_cell_the_run_does_not_have_or_a_wrong_variant(app, backend):  # noqa: F811
    run_id, model, suite = finished_run(app)
    with pytest.raises(ValueError, match='no .* cell'):
        fb.freeze(spec_for(run_id, model, 'libero_10' if suite != 'libero_10' else 'libero_goal'), app)
    spec = spec_for(run_id, model, suite)
    spec['cells'][f'{model}/rtn@triton'] = spec['cells'].pop(f'{model}/rtn')
    with pytest.raises(ValueError, match='variant'):
        fb.freeze(spec, app)


def test_refuses_cells_whose_initial_states_differ(app, backend, monkeypatch):  # noqa: F811
    run_id, model, suite = finished_run(app)
    real = fb.collect

    def other_states(workbench, run_id, model, method, variant, suite):
        c = real(workbench, run_id, model, method, variant, suite)
        if method == 'rtn':
            c['episodes'][0][4] = 'another state'
        return c
    monkeypatch.setattr(fb, 'collect', other_states)
    with pytest.raises(ValueError, match='initial states differ'):
        fb.freeze(spec_for(run_id, model, suite), app)


def test_refuses_methods_evaluated_on_different_checkpoints(app, backend, monkeypatch):  # noqa: F811
    run_id, model, suite = finished_run(app)
    real = fb.collect
    monkeypatch.setattr(fb, 'collect', lambda wb, r, m, method, v, s: {
        **real(wb, r, m, method, v, s), **({'checkpoint_sha256': 'other'} if method == 'rtn' else {})})
    with pytest.raises(ValueError, match='different checkpoint'):
        fb.freeze(spec_for(run_id, model, suite), app)


def test_checkpoint_identity_covers_a_directory_or_a_single_file(tmp_path, unhashed_inputs):
    identity_of = unhashed_inputs   # the real function
    d = tmp_path / 'ckpt'
    identity = {'files': {str(d / 'a.bin'): '1', str(d / 'sub/b.bin'): '2', str(tmp_path / 'other.bin'): '3',
                          str(tmp_path / 'single.pt'): '4'}}
    assert identity_of(identity, str(d)) != identity_of(identity, str(tmp_path / 'single.pt'))
    identity['files'][str(tmp_path / 'other.bin')] = 'changed'   # outside the checkpoint: no effect
    assert identity_of(identity, str(d)) == identity_of(
        {'files': {str(d / 'a.bin'): '1', str(d / 'sub/b.bin'): '2'}}, str(d))
    with pytest.raises(ValueError):
        identity_of(identity, str(tmp_path / 'missing'))


def test_efficiency_profile_comes_from_one_validated_run(app, backend):  # noqa: F811
    run_id, model, suite = finished_run(app)
    spec = spec_for(run_id, model, suite)
    spec['efficiency'] = {'profile': 'test-gpu', 'run': run_id, 'hardware': {'gpu': 'X'}}
    eff = fb.freeze(spec, app)['efficiency']
    assert eff['profile'] == 'test-gpu' and eff['run_id'] == run_id and len(eff['report_sha256']) == 64
    assert {(r['model'], r['method']) for r in eff['rows']} == {(model, 'fp16'), (model, 'rtn')}
    assert all('per_action_ms' in r and 'steady_nvml_gib' in r for r in eff['rows'])
