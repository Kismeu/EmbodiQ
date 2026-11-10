"""LIBERO-plus: the subset builder, process-local selection of the package, and the manifest-driven factory.

None of this runs LIBERO-plus code: the checkouts here are minimal fakes with its layout.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from embodiq import pipeline as p
from embodiq.benchmarks import liberoplus as lp

spec_ = importlib.util.spec_from_file_location('make_liberoplus_subset', p.ROOT / 'tools/make_liberoplus_subset.py')
subset = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(subset)

BASES = {'libero_spatial': ['pick_up_the_bowl', 'pick_up_the_cup'],
         'libero_object': ['pick_up_the_soup'], 'libero_goal': ['open_the_drawer'],
         'libero_10': ['LIVING_ROOM_SCENE2_put_the_box_in_the_basket']}


def bddl(path, language):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'(define (problem LIBERO_Tabletop_Manipulation)\n  (:language {language})\n)\n')


def task_map_file(root, tasks):
    path = root / 'libero/libero/benchmark/libero_suite_task_map.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'libero_task_map = {tasks!r}\n')


def fake_checkouts(tmp_path):
    """An original LIBERO with the base tasks and a LIBERO-plus with one variant per category."""
    orig, plus = tmp_path / 'LIBERO', tmp_path / 'LIBERO-plus'
    task_map_file(orig, BASES)
    lib = plus / 'libero/libero'
    tasks, classes = {}, {}
    for suite, bases in BASES.items():
        names, entries = [], []
        for base in bases:
            language = ' '.join(base.split('SCENE2_')[-1].split('_'))
            bddl(orig / 'libero/libero/bddl_files' / suite / f'{base}.bddl', language)
            bddl(lib / 'bddl_files' / suite / f'{base}.bddl', language)
            (lib / 'init_files' / suite).mkdir(parents=True, exist_ok=True)
            (lib / 'init_files' / suite / f'{base}.pruned_init').write_bytes(base.encode())
            variants = {
                f'{base}_view_10_0_100_0_0_initstate_0': 'Camera Viewpoints',
                f'{base}_view_0_0_100_0_0_initstate_0_noise_3': 'Sensor Noise',
                f'{base}_language_2': 'Language Instructions',
                f'{base}_table_4': 'Background Textures',
                f'{base}_light_7': 'Light Conditions',
                f'{base}_add_1': 'Objects Layout'}
            for name, category in variants.items():
                names.append(name)
                entries.append({'id': len(entries) + 1, 'name': name, 'category': category, 'difficulty_level': 2})
                if '_view_' not in name:
                    bddl(lib / 'bddl_files' / suite / f'{name}.bddl',
                         'please ' + language if 'language' in name else
                         language.replace('the', 'the red', 1) if '_add_' in name else language)
                if '_add_' in name:
                    (lib / 'init_files/libero_newobj' / suite).mkdir(parents=True, exist_ok=True)
                    (lib / 'init_files/libero_newobj' / suite / f'{name}.pruned_init').write_bytes(name.encode())
        tasks[suite], classes[suite] = names, entries
    task_map_file(plus, tasks)
    (lib / 'benchmark/task_classification.json').write_text(json.dumps(classes))
    return orig, plus


def test_catalog_maps_every_variant_to_its_base_task_init_file_and_prompt(tmp_path):
    orig, plus = fake_checkouts(tmp_path)
    tasks = {t['name']: t for t in subset.catalog(plus, orig)}
    view = tasks['pick_up_the_cup_view_10_0_100_0_0_initstate_0']
    assert view['base_task_id'] == 1 and view['view'] == [10, 0, 100, 0, 0]
    assert view['bddl'] == 'bddl_files/libero_spatial/pick_up_the_cup.bddl'
    assert view['init_file'] == 'init_files/libero_spatial/pick_up_the_cup.pruned_init'
    assert view['prompt'] == 'pick up the cup' and not view['prompt_changed']   # not "... view 10 0 100 0 0"
    assert tasks['pick_up_the_bowl_view_0_0_100_0_0_initstate_0_noise_3']['noise'] == 3
    assert tasks['pick_up_the_bowl_language_2']['prompt'] == 'please pick up the bowl'
    assert tasks['pick_up_the_bowl_table_4']['init_file'] == 'init_files/libero_spatial/pick_up_the_bowl.pruned_init'
    assert tasks['pick_up_the_bowl_light_7']['init_file'] == 'init_files/libero_spatial/pick_up_the_bowl.pruned_init'
    layout = tasks['pick_up_the_bowl_add_1']
    assert layout['init_file'] == 'init_files/libero_newobj/libero_spatial/pick_up_the_bowl_add_1.pruned_init'
    assert layout['prompt_changed']
    scene = tasks['LIVING_ROOM_SCENE2_put_the_box_in_the_basket_view_10_0_100_0_0_initstate_0']
    assert scene['base_task_id'] == 0 and scene['prompt'] == 'put the box in the basket'


def test_selection_is_stratified_deterministic_and_weighted(tmp_path):
    orig, plus = fake_checkouts(tmp_path)
    tasks = subset.catalog(plus, orig)
    chosen = subset.select(tasks, 1)
    assert chosen == subset.select(list(reversed(tasks)), 1)
    strata = {tuple(t['stratum']) for t in chosen}
    assert len(chosen) == len(strata) == 4 * 6        # suites x categories, one each
    spatial = [t for t in chosen if t['suite'] == 'libero_spatial']
    assert {t['base_task_id'] for t in spatial} <= {0, 1} and all(t['weight'] == 2 for t in spatial)
    assert sum(t['weight'] for t in chosen) == len(tasks)


def test_unknown_base_task_is_rejected(tmp_path):
    orig, plus = fake_checkouts(tmp_path)
    task_map_file(orig, {**BASES, 'libero_spatial': ['pick_up_the_bowl']})
    with pytest.raises(ValueError, match='not an original LIBERO task'):
        subset.catalog(plus, orig)


def run_python(code, **env):
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, 'PYTHONPATH': str(p.ROOT / 'src'), **env})


def test_activate_selects_the_checkout_for_this_process_only(tmp_path):
    orig, plus = fake_checkouts(tmp_path)
    (plus / 'libero/libero/assets/scenes').mkdir(parents=True)
    (plus / 'libero/__init__.py').write_text('')
    (plus / 'libero/libero/__init__.py').write_text('import os\nCONFIG = os.environ["LIBERO_CONFIG_PATH"]\n')
    cfg = tmp_path / 'cfg'
    out = run_python(f'import sys; from embodiq.benchmarks import liberoplus as lp; lp.activate({str(plus)!r})\n'
                     'import libero.libero as L; print(L.__file__); print(L.CONFIG)',
                     EMBODIQ_LIBEROPLUS_CONFIG=str(cfg))
    assert out.returncode == 0, out.stderr[-800:]
    module, config = out.stdout.split()
    assert Path(module).resolve() == (plus / 'libero/libero/__init__.py').resolve() and config == str(cfg)
    text = (cfg / 'config.yaml').read_text()
    assert f'bddl_files: {(plus / "libero/libero/bddl_files").resolve()}' in text
    assert str(Path.home() / '.libero') not in text


def test_activate_refuses_after_libero_was_imported_or_without_assets(tmp_path):
    orig, plus = fake_checkouts(tmp_path)
    with pytest.raises(FileNotFoundError, match='assets'):
        lp.activate(plus)
    (plus / 'libero/libero/assets/scenes').mkdir(parents=True)
    out = run_python(f'import sys, types; sys.modules["libero"] = types.ModuleType("libero")\n'
                     f'from embodiq.benchmarks import liberoplus as lp; lp.activate({str(plus)!r})',
                     EMBODIQ_LIBEROPLUS_CONFIG=str(tmp_path / 'cfg'))
    assert out.returncode != 0 and 'already imported' in out.stderr


class FakeTask:
    def __init__(self, name):
        self.name, self.problem_folder, self.bddl_file = name, 'libero_spatial', name + '.bddl'


class FakeBase:
    def __init__(self, names):
        self.names, self.made = names, []

    def _suite(self, suite):
        names = self.names
        return type('S', (), {'get_task': staticmethod(lambda i: FakeTask(names[i]))})

    def make(self, suite, task_id, *, resolution=256, seed=0):
        self.made.append(task_id)
        return 'env', 'leaky description'

    def dummy_action(self):
        return [0] * 7


def factory_for(tmp_path):
    import torch
    orig, plus = fake_checkouts(tmp_path)
    tasks = subset.select(subset.catalog(plus, orig), 100)   # everything, with the stratum fields
    lib = plus / 'libero/libero'
    for t in tasks:   # real state files: 2-D, or 1-D for the object-layout ones
        path = lib / t['init_file']
        torch.save(np.arange(8.0) if '_add_' in t['name'] else np.arange(16.0).reshape(2, 8), path)
        t['init_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'schema': lp.SCHEMA, 'name': 't', 'sha256': 'm', 'tasks': tasks}
    names = [t['name'] for t in tasks if t['suite'] == 'libero_spatial']
    base = FakeBase(names)
    return lp.LiberoPlusEnvFactory(base, manifest, plus), base, tasks


def test_factory_uses_the_manifest_state_and_prompt(tmp_path, monkeypatch):
    factory, base, tasks = factory_for(tmp_path)
    monkeypatch.setattr(lp, 'check_active', lambda root: None)
    ids = factory.task_ids('libero_spatial')
    assert ids == list(range(12))
    view = next(t for t in tasks if t['suite'] == 'libero_spatial' and 'view_10' in t['name'])
    assert factory.task_description('libero_spatial', view['task_id']) == 'pick up the bowl'
    states = factory.initial_states('libero_spatial', view['task_id'], 1)
    assert states.shape == (1, 8) and states[0, 0] == 0
    layout = next(t for t in tasks if t['suite'] == 'libero_spatial' and '_add_' in t['name'])
    assert factory.initial_states('libero_spatial', layout['task_id'], 1).shape == (1, 8)
    made = []
    import types
    monkeypatch.setitem(sys.modules, 'libero.libero.envs', types.SimpleNamespace(
        OffScreenRenderEnv=lambda **kw: made.append(kw) or types.SimpleNamespace(seed=made.append)))
    monkeypatch.setitem(sys.modules, 'libero.libero', types.SimpleNamespace(get_libero_path=lambda k: '/b'))
    factory.make('libero_spatial', view['task_id'], resolution=128, seed=42)
    # the virtual name carries the camera perturbation; a str, not a Path
    assert made == [{'bddl_file_name': f"/b/libero_spatial/{view['name']}.bddl",
                     'camera_heights': 128, 'camera_widths': 128}, 42]
    aux = factory.episode_aux('libero_spatial', view['task_id'])['liberoplus']
    assert aux['category'] == 'Camera Viewpoints' and aux['manifest_sha256'] == 'm'
    with pytest.raises(ValueError, match='one trial'):
        factory.initial_states('libero_spatial', view['task_id'], 2)
    with pytest.raises(ValueError, match='not in the subset'):
        factory.task_description('libero_spatial', 999)


def test_factory_refuses_changed_files_or_a_different_task_order(tmp_path, monkeypatch):
    factory, base, tasks = factory_for(tmp_path)
    monkeypatch.setattr(lp, 'check_active', lambda root: None)
    first = tasks[0]
    (factory.root / 'libero/libero' / first['init_file']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed since'):
        factory.initial_states(first['suite'], first['task_id'], 1)
    base.names = list(reversed(base.names))
    with pytest.raises(ValueError, match='the manifest says'):   # checked before any env is built
        factory.make(first['suite'], first['task_id'])


def test_protocol_is_v3_with_one_trial():
    from embodiq.core.protocol import PROTOCOLS
    plus, v3 = PROTOCOLS['liberoplus.v1'], PROTOCOLS['unified.v3']
    assert plus.num_trials_per_task == 1
    assert plus.max_steps == v3.max_steps and plus.seed_base == v3.seed_base and plus.reseed_each_episode


@pytest.mark.parametrize('extra, message', [
    (['--benchmark', 'liberoplus'], 'requires --benchmark-manifest'),
    (['--benchmark', 'liberoplus', '--benchmark-manifest', 'm.json', '--trials', '50'], 'with --trials 1'),
    (['--benchmark-manifest', 'm.json'], 'apply to --benchmark liberoplus only'),
])
def test_entry_rejects_inconsistent_benchmark_arguments(extra, message, capsys):
    from embodiq.entry import run_adapter
    with pytest.raises(SystemExit):
        run_adapter.main(['--suite', 'libero_goal', '--out', 'x'] + extra)
    assert message in capsys.readouterr().err


def test_frozen_manifest_matches_its_generator_schema():
    doc = lp.load_manifest(p.ROOT / 'configs/benchmarks/liberoplus_subset_v1.json')
    assert doc['trials_per_task'] == 1 and len(doc['tasks']) == 833
    assert {t['suite'] for t in doc['tasks']} == set(subset.SUITES)
    assert all(len({t['base_task_id'] for t in doc['tasks'] if t['suite'] == s}) == 10 for s in subset.SUITES)


def test_robustness_report_rates_retention_and_paired_delta(tmp_path):
    spec = importlib.util.spec_from_file_location('report_robustness', p.ROOT / 'tools/report_robustness.py')
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    orig, plus = fake_checkouts(tmp_path)
    tasks = subset.select(subset.catalog(plus, orig), 100)
    manifest = {'schema': lp.SCHEMA, 'name': 't', 'sha256': 'm', 'tasks': tasks}

    def results(method, fails):
        out = tmp_path / method
        for t in tasks:
            ok = t['category'] not in fails
            d = {'protocol': {'name': 'liberoplus.v1'}, 'task_suite': t['suite'], 'task_id': t['task_id'],
                 'episodes': [{'episode_idx': 0, 'status': 'success' if ok else 'timeout',
                               'aux': {'liberoplus': {'manifest_sha256': 'm'}}}]}
            path = out / t['suite'] / f"gpu0_task{t['task_id']}_results.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(d))
        return out
    def clean(rate):
        return {s: {'success_rate': rate} for s in subset.SUITES}
    baseline = {'name': 'b', 'rows': [{'model': 'm', 'method': 'fp16', 'variant': '', 'suites': clean(1.0)},
                                      {'model': 'm', 'method': 'rtn', 'variant': '', 'suites': clean(0.8)}]}
    doc = rr.report(manifest, 'm', {'fp16': results('fp16', {'Camera Viewpoints'}),
                                    'rtn': results('rtn', {'Camera Viewpoints', 'Sensor Noise'})}, baseline)
    fp16, rtn = doc['methods']['fp16'], doc['methods']['rtn']
    assert fp16['by_category']['Camera Viewpoints'] == 0 and fp16['by_category']['Light Conditions'] == 1
    assert abs(fp16['srs'] - 5 / 6) < 1e-9   # six categories in the fake, one fully failed
    assert abs(rtn['retention']['Light Conditions'] - 1 / 0.8) < 1e-9 and rtn['retention']['Sensor Noise'] == 0
    assert rtn['vs_fp16']['Sensor Noise']['delta_pts'] == -100 and rtn['vs_fp16']['Light Conditions']['delta_pts'] == 0
    lo, hi = rtn['delta_srs_ci95']
    assert lo <= rtn['delta_srs'] <= hi
    assert 'ΔSRS' in rr.markdown(doc)
    bad = results('other', set())
    next(bad.rglob('*.json')).unlink()
    with pytest.raises(ValueError, match='no result'):
        rr.outcomes(manifest, bad)


def test_activate_restores_the_numpy_alias_liberoplus_uses(tmp_path):
    orig, plus = fake_checkouts(tmp_path)
    (plus / 'libero/libero/assets/scenes').mkdir(parents=True)
    out = run_python('import numpy as np\nnp.__dict__.pop("float_", None)\n'
                     f'from embodiq.benchmarks import liberoplus as lp; lp.activate({str(plus)!r})\n'
                     'print(np.float_ is np.float64)', EMBODIQ_LIBEROPLUS_CONFIG=str(tmp_path / 'cfg'))
    assert out.returncode == 0 and out.stdout.strip() == 'True', out.stderr[-500:]


def plus_config(tmp_path, monkeypatch):
    """The openvla test config switched to a 2-suite LIBERO-plus subset of the fake checkout."""
    from test_pipeline import config
    orig, plus = fake_checkouts(tmp_path)
    tasks = subset.select(subset.catalog(plus, orig), 100)
    manifest = tmp_path / 'subset.json'
    manifest.write_text(json.dumps({'schema': lp.SCHEMA, 'name': 'fake', 'trials_per_task': 1, 'tasks': tasks}))
    cfg = config(tmp_path)
    cfg['benchmark'].update(name='liberoplus', suites=['libero_spatial', 'libero_goal'],
                            manifest=str(manifest), root=str(plus))
    cfg.update(protocol='liberoplus.v1', trials_per_task=1)
    cfg['resource']['measure'] = False
    monkeypatch.setenv('EMBODIQ_PYTHON_OPENVLA_PLUS', sys.executable)
    return cfg, manifest, tasks


def plus_worker(cmd, env, log, **kwargs):
    """A LIBERO-plus evaluator: one episode per task, stamped with the manifest it ran."""
    from test_report_matrix import run as result
    if 'embodiq.pipeline_report' in cmd:
        from embodiq import pipeline_report
        return 0 if pipeline_report.generate_report(Path(cmd[-1]))['complete'] else 1
    arg = lambda k: cmd[cmd.index(k) + 1]  # noqa: E731
    manifest = lp.load_manifest(arg('--benchmark-manifest'))
    entries = {t['task_id']: t for t in manifest['tasks'] if t['suite'] == arg('--suite')}
    for task in map(int, arg('--tasks').split(',')):
        d = result(method=arg('--quant'), suite=arg('--suite'), task=task)
        d['policy']['checkpoint'] = arg('--checkpoint')
        d['protocol'] = json.loads(json.dumps(__import__('dataclasses').asdict(
            __import__('embodiq.core.protocol', fromlist=['x']).PROTOCOLS['liberoplus.v1'])))
        ok = arg('--quant') == 'fp16' or entries[task]['category'] != 'Light Conditions'
        d['episodes'] = [{'episode_idx': 0, 'seed': 42, 'status': 'success' if ok else 'timeout',
                          'aux': {'initial_state_file_sha256': entries[task]['init_sha256'],
                                  'liberoplus': {'manifest_sha256': manifest['sha256']}}}]
        d['metrics'].update(n_episodes=1, n_success=int(ok), n_timeout=int(not ok))
        d['run']['status'] = 'ok'
        out = Path(arg('--out')) / arg('--suite') / f'gpu0_task{task}_results.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d))
    return 0


def test_pipeline_runs_a_liberoplus_subset_and_reports_robustness(tmp_path, monkeypatch):
    from test_pipeline import fake_bind
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    monkeypatch.setattr(p, 'run_child', plus_worker)
    cfg, manifest, tasks = plus_config(tmp_path, monkeypatch)
    root, state = p.create_pipeline(cfg, tmp_path / 'runs')
    plan = p.read(root / 'plan.json')
    assert {s['stage'] for s in plan['stages']} == {'rollout', 'report'}      # no resource stage
    job = plan['jobs'][0]
    assert job['task_ids'] == sorted(t['task_id'] for t in tasks if t['suite'] == job['suite'])
    rollout = next(s for s in plan['stages'] if s['stage'] == 'rollout')
    cmd, env = p.stage_command(root, plan, rollout, 0)
    assert cmd[cmd.index('--benchmark') + 1] == 'liberoplus' and cmd[cmd.index('--benchmark-manifest') + 1] == str(manifest)
    assert 'MAGICK_HOME' in env
    assert p.execute_pipeline(root) == 0
    doc = p.read(root / 'report/report.json')
    assert doc['complete'] and doc['reports'] == {'openvla': 'robustness_openvla.json'}
    rob = p.read(root / 'report/robustness_openvla.json')
    assert rob['suites'] == ['libero_spatial', 'libero_goal']
    assert rob['methods']['rtn']['by_category']['Light Conditions'] == 0
    assert rob['methods']['rtn']['vs_fp16']['Light Conditions']['delta_pts'] == -100


def test_liberoplus_rollout_from_another_manifest_is_rejected(tmp_path, monkeypatch):
    from test_pipeline import fake_bind
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])

    def other_manifest(cmd, env, log, **kwargs):
        code = plus_worker(cmd, env, log, **kwargs)
        for f in Path(tmp_path / 'runs').rglob('*_results.json'):
            d = json.loads(f.read_text())
            d['episodes'][0]['aux']['liberoplus']['manifest_sha256'] = 'other'
            f.write_text(json.dumps(d))
        return code
    monkeypatch.setattr(p, 'run_child', other_manifest)
    cfg, *_ = plus_config(tmp_path, monkeypatch)
    root, _ = p.create_pipeline(cfg, tmp_path / 'runs')
    assert p.execute_pipeline(root) != 0
    assert any('episode identity mismatch' in str(j.get('error')) for j in p.read(root / 'run.json')['jobs'])


def test_liberoplus_config_rules():
    from embodiq.config import validate_config
    from embodiq.pipeline import prepare_config
    cfg = prepare_config(p.ROOT / 'configs/stage_fp16_rtn.json')
    cfg['benchmark'].update(name='liberoplus', manifest='configs/benchmarks/liberoplus_subset_v1.json')
    errors = validate_config(cfg)
    assert any("protocol 'liberoplus.v1'" in e for e in errors) and any('resource.measure' in e for e in errors)
    cfg.update(protocol='liberoplus.v1', trials_per_task=1)
    cfg['resource']['measure'] = False
    assert validate_config(cfg) == []
