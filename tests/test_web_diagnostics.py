from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import json
from pathlib import Path
from threading import Event

import pytest

# Explicit imports work both when test_web is collected first and in isolation.
from test_web import app, body, http  # noqa: F401


def test_capabilities_expose_registered_extensions(http):
    status, caps = http('/api/capabilities')
    assert status == 200
    assert {'rtn', 'gptq', 'smoothquant', 'fp8'} <= set(caps['quant_methods'])
    assert {'libero', 'liberoplus', 'simpler', 'calvin'} <= set(caps['benchmarks'])
    assert {'rtn', 'rtn_mixed', 'awq'} <= set(caps['baseline_methods'])


def test_diagnostics_lists_complete_json(http, app, tmp_path):
    app._results_root = tmp_path / 'results'
    app._results_root.mkdir()
    report = {'methods': {'fp8': {'conformance': {'real': {'rel_l2': .01}}}}}
    (app._results_root / 'sample.json').write_text(json.dumps(report))
    status, data = http('/api/diagnostics')
    assert status == 200
    assert data['reports'][0]['name'] == 'sample.json'
    assert data['reports'][0]['report'] == report


def test_published_replay_invalidates_caches_and_serves_ranges(http, app, tmp_path):
    from embodiq.core.replays import FEATURED_REPORT, SCHEMA
    from embodiq.runner import _atomic

    app._results_root = root = tmp_path / 'results'
    rid, sid = 'closed_loop_pi05_robocasa', 'robocasa_single:t2:e1'
    base = f'/replays/{rid}'
    folder = root / 'replays' / rid
    row = dict(task_id=2, episode_idx=1, task_description='open cabinet', init_sha='same')
    report = dict(model='pi05', task_suite='robocasa_single', benchmark='RoboCasa', status='completed',
                  groups={'nf4': dict(n=1, sr=0), 'bf16': dict(n=1, sr=1)},
                  episode_rows=[dict(row, method='bf16', success=True), dict(row, method='nf4', success=False)])
    _atomic(root / f'{rid}.json', report)
    summary, = http('/api/reports')[1]['reports']
    assert not summary['has_replays'] and summary['replay_count'] == 0
    assert not http(f'/api/reports/{rid}')[1]['sample_videos']
    sample = dict(row, sample_id=sid, file='task2_ep001.json', scene=None, quant_method='nf4',
                  fp16_video=base + '/videos/task2_ep001_fp16.mp4', quant_video=base + '/videos/task2_ep001_nf4.mp4')
    manifest = dict(schema=SCHEMA, report_id=rid, model='π0.5', benchmark='RoboCasa', default_sample=sid,
                    quant_method='nf4', episodes=[sample])
    _atomic(folder / sample['file'], {'sample_id': sid})
    (folder / 'videos').mkdir()
    for method in ('fp16', 'nf4'):
        (folder / 'videos' / f'task2_ep001_{method}.mp4').write_bytes(b'0123456789')
    _atomic(folder / 'manifest.json', manifest)

    summary, = http('/api/leaderboard')[1]['reports']
    assert summary['has_replays'] and summary['replay_count'] == 1
    detail = http(f'/api/reports/{rid}')[1]
    assert detail['sample_videos'] == [sample]
    assert detail['method_outcomes']['bf16'][sid]['video'] == sample['fp16_video']
    assert detail['method_outcomes']['nf4'][sid]['video'] == sample['quant_video']
    status, data = http('/api/replays')
    assert status == 200
    featured, recorded = data['replays']
    assert featured['has_3d'] and featured['report_id'] == FEATURED_REPORT and len(featured['episodes']) == 5
    assert recorded == dict(manifest, has_3d=False)
    assert http(base + '/manifest.json') == (200, manifest)
    assert http(base + '/' + sample['file']) == (200, {'sample_id': sid})
    assert http(sample['quant_video']) == (200, b'0123456789')
    assert http(sample['fp16_video'], headers={'Range': 'bytes=2-5'}) == (206, b'2345')
    assert http(sample['quant_video'], headers={'Range': 'bytes=-3'}) == (206, b'789')
    assert http(sample['quant_video'], headers={'Range': 'bytes=10-'})[0] == 416
    (folder / 'manifest.json').unlink()
    assert not http('/api/reports')[1]['reports'][0]['has_replays']
    assert not http(f'/api/reports/{rid}')[1]['sample_videos']


def test_replay_cache_keeps_other_running_jobs_independent(app, tmp_path):
    from embodiq.runner import _atomic

    app._results_root = tmp_path
    rid = 'closed_loop_vla_adapter_liberoplus_v1'
    other = 'closed_loop_other'
    report = {'model': 'vla_adapter', 'benchmark': 'LIBERO-Plus', 'task_suite': 'libero_10',
              'status': 'completed', 'groups': {'fp16': {'n': 1, 'sr': 1}}}
    _atomic(tmp_path / f'{rid}.json', report)
    first = app.report_detail(rid)
    _atomic(tmp_path / f'{other}.json', report)
    _atomic(tmp_path / 'replays' / other / 'manifest.json', {})
    assert app.report_detail(other)['report_id'] == other
    assert app.report_detail(rid) is first

    _atomic(tmp_path / f'{rid}.json', dict(report, seed=42))
    assert app.report_detail(rid)['raw']['seed'] == 42
    _atomic(tmp_path / f'{rid}_selector_v1.json', {'candidate_layers': 7})
    assert app.report_detail(rid)['attached_selector']['candidate_layers'] == 7
    _atomic(tmp_path / 'kernel_bench_vla_adapter_v1.json', {'results': {}})
    assert app.report_detail(rid)['attached_kernel'] == {'results': {}}


@pytest.mark.parametrize('disconnect', [BrokenPipeError, ConnectionResetError])
def test_cancelled_video_range_does_not_block_report(http, app, tmp_path, monkeypatch, disconnect):
    from embodiq.web.server import Handler

    app._results_root = tmp_path
    video = '/replays/old/videos/a.mp4'
    path = tmp_path / video.lstrip('/')
    path.parent.mkdir(parents=True)
    path.write_bytes(b'0123456789')
    monkeypatch.setattr(app, 'report_detail', lambda rid: {'report_id': rid})

    # Hold the first range write until the other connection has received its JSON.
    started, release = Event(), Event()
    writes = []
    end_headers = Handler.end_headers

    def intercept_range(handler):
        end_headers(handler)
        if handler.path == video:
            def write(data):
                writes.append(data)
                started.set()
                release.wait(5)
                raise disconnect()
            handler.wfile.write = write

    monkeypatch.setattr(Handler, 'end_headers', intercept_range)
    with ThreadPoolExecutor(max_workers=1) as pool:
        stream = pool.submit(http, video, headers={'Range': 'bytes=2-5'})
        try:
            assert started.wait(5)
            assert http('/api/reports/next') == (200, {'report_id': 'next'})
            assert not stream.done()
        finally:
            release.set()
        with pytest.raises(IncompleteRead):
            stream.result(timeout=5)
    assert writes == [b'2345']
    assert http('/api/reports/next') == (200, {'report_id': 'next'})


def test_replay_routes_reject_traversal_and_symlinks(http, app, tmp_path):
    app._results_root = root = tmp_path / 'results'
    folder = root / 'replays' / 'example'
    (folder / 'videos').mkdir(parents=True)
    (folder / 'valid.json').write_text('{}')
    (folder / 'secret.txt').write_text('private')
    (folder / 'valid.mp4').write_bytes(b'private')
    (folder / 'manifest.json').symlink_to(folder / 'valid.json')
    (folder / 'videos' / 'link.mp4').symlink_to(folder / 'valid.mp4')
    (folder / 'videos' / 'invalid.json').write_text('{}')
    (folder.parent / 'alias').symlink_to(folder, target_is_directory=True)
    other = folder.parent / 'other'
    other.mkdir()
    (other / 'videos').symlink_to(folder, target_is_directory=True)
    (other / 'manifest.json').write_text('{')
    for path in ('../example/valid.json', 'example/../example/valid.json', '%2e%2e/example/valid.json',
                 'example/%2Fvalid.json', 'example/valid.json/', 'example/secret.txt', 'example/valid.mp4',
                 'example/videos/invalid.json', 'alias/valid.json', 'example/manifest.json', 'example/videos/link.mp4',
                 'other/videos/valid.mp4', 'example/videos/../valid.mp4', 'example/missing.json'):
        assert http('/replays/' + path)[0] == 404, path
    assert http('/replays/example/valid.json', {})[0] == 404
    assert len(http('/api/replays')[1]['replays']) == 1
    assert not app.leaderboard()['errors']


def test_compare_accepts_uploaded_jsonl_paths(http, tmp_path):
    baseline = tmp_path / 'base.jsonl'
    variant = tmp_path / 'variant.jsonl'
    rows = [
        {'suite': 'pick', 'task_id': 0, 'episode_idx': i, 'success': ok}
        for i, ok in enumerate([True, True, False, False, True])
    ]
    baseline.write_text('\n'.join(json.dumps(row) for row in rows))
    variant.write_text('\n'.join(json.dumps({**row, 'success': i < 2}) for i, row in enumerate(rows)))
    status, result = http('/api/compare', {'baseline': str(baseline), 'variant': str(variant)})
    assert status == 200
    assert (result['n'], result['n11'], result['n10'], result['n01'], result['n00']) == (5, 2, 1, 0, 2)
    assert result['by_task'][0]['n10_rate'] == .2
    assert result['gate'] == 'FAIL'


def test_plugin_upload_registers_and_publishes_all_formats(http, app, tmp_path, monkeypatch):
    from embodiq import pipeline
    from embodiq.quant import registry
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(registry, 'METHODS', registry.METHODS.copy())
    app._results_root = tmp_path / 'results'
    app._uploads_root = tmp_path / 'uploads'
    plugin = '''from embodiq.quant.registry import register_method
PLUGIN_NAME = "web_plugin_v1"
@register_method(PLUGIN_NAME, w_bit=8)
def build(linear, spec, inputs):
    return linear
'''
    status, saved = http('/api/plugins', {'name': 'web_plugin_v1.py', 'content': plugin})
    assert status == 201
    assert saved['path'] == 'plugins/web_plugin_v1.py'
    assert 'web_plugin_v1' in saved['capabilities']['quant_methods']
    status, _ = http('/api/plugins', {'name': 'uploaded.json', 'content': json.dumps({'ok': True})})
    assert status == 201
    status, _ = http('/api/plugins', {'name': 'episodes.jsonl', 'content': '{"success":true}\n'})
    assert status == 201
    status, listing = http('/api/plugins')
    assert status == 200
    assert {row['name'] for row in listing['plugins']} >= {'web_plugin_v1.py', 'uploaded.json', 'episodes.jsonl'}
    assert http('/api/diagnostics')[1]['reports'][0]['name'] == 'uploaded.json'

def test_diagnostics_skips_hidden_reports(http, app, tmp_path):
    app._results_root = tmp_path / 'results'
    app._results_root.mkdir()
    (app._results_root / '.hash_cache.json').write_text('{"cache": true}')
    (app._results_root / 'visible.json').write_text('{"ok": true}')
    status, data = http('/api/diagnostics')
    assert status == 200
    assert [row['name'] for row in data['reports']] == ['visible.json']


def test_run_workflow_exposes_registered_methods():
    html = Path('src/embodiq/web/static/index.html').read_text()
    js = Path('src/embodiq/web/static/app.js').read_text()
    assert all(f'href="#{step}"' in html for step in ('leaderboard', 'create', 'runs', 'assets'))
    from embodiq.core.leaderboard import METHOD_REGISTRY
    assert all(method in METHOD_REGISTRY for method in ('gptq', 'smoothquant', 'fp8'))
    assert all(k not in js for k in ('lbUpper', 'lbCohort', 'lbMethods'))


def test_echarts_bundle_is_served_offline(http):
    status, payload = http('/echarts.min.js')
    assert status == 200
    assert payload.lstrip().startswith(b'/*') and len(payload) == 1034102


def test_fine_grained_report_appears_in_diagnostics(http, app, tmp_path):
    app._results_root = tmp_path / 'results'
    app._results_root.mkdir()
    report = {'schema': 'pi05_fine_grained_selector_v1', 'results': {'fine': {'metrics': {}}}}
    (app._results_root / 'pi05_fine_grained_selector_v1.json').write_text(json.dumps(report))
    status, data = http('/api/diagnostics')
    assert status == 200
    assert data['reports'][0]['report']['schema'] == 'pi05_fine_grained_selector_v1'


def test_compare_validation_invalid_overrides_gate(http, tmp_path):
    base = tmp_path / 'base.jsonl'
    variant = tmp_path / 'variant.jsonl'
    row = {'suite': 'pick', 'task_id': 0, 'episode_idx': 0, 'success': True}
    base.write_text(json.dumps({**row, 'meta': {'checkpoint_sha256': 'a'}}))
    variant.write_text(json.dumps({**row, 'meta': {'checkpoint_sha256': 'b'}}))
    status, result = http('/api/compare', {'baseline': str(base), 'variant': str(variant), 'max_n10_rate': 1})
    assert status == 200
    assert result['validation']['status'] == 'INVALID'
    assert result['gate'] == 'INVALID'


def test_standard_methods_are_selectable_in_managed_preview(http, app, tmp_path):
    from embodiq import pipeline
    from embodiq.config import build_plan
    from embodiq.runner import command_for_job, preflight_job

    status, caps = http('/api/capabilities')
    assert status == 200
    ready = {mid for mid, state in caps['methods'].items() if state == 'ready'}
    assert ready == {'fp16', 'smoothquant', 'fp8', 'rtn_mixed', 'quantvla', 'qvla', 'eaqvla', 'quarot',
                     'awq', 'nf4', 'hqq', 'rtn', 'gptq'}
    assert ready <= set(caps['quant_methods'])
    assert {m['id'] for m in caps['method_catalog']} == ready
    assert {'libero', 'liberoplus', 'robodojo', 'robolab120', 'simpler', 'calvin', 'robotwin2',
            'robocasa', 'maniskill3', 'rlbench'} <= set(caps['benchmarks'])
    # Web selection must work even with a pre-v5 experiment file.
    config = json.loads(app.config.read_text())
    config['models']['openvla']['calibration_by_suite'] = {
        'libero_spatial': str(tmp_path / 'openvla_spatial_calib_512.pt')}
    config['quantization'] = {k: v for k, v in config['quantization'].items()
                              if k in ('fp16', 'rtn', 'rtn_mixed', 'awq', 'hsa')}
    app.config.write_text(json.dumps(config))
    request = body()
    request['methods'] = sorted(ready)
    status, preview = http('/api/preview', request)
    assert status == 200, preview
    assert preview['rollout_stages'] == preview['resource_stages'] == 13
    assert preview['episodes'] == 6500 and preview['total_stages'] == 29
    assert preview['missing_calibrations'] == ['openvla_spatial_calib_512.pt']
    assert list(app.root.iterdir()) == []
    jobs = build_plan(pipeline.prepare_config(app.config, methods=request['methods']))
    assert {job['quant'] for job in jobs} == ready
    for job in jobs:
        mid = job['quant']
        if mid in ('awq', 'rtn_mixed'):
            continue  # These have dedicated artifact generation and selector stages.
        cmd, _ = command_for_job(job, output=app.root, gpu=0)
        assert cmd[cmd.index('--quant') + 1] == mid
        if mid in {'smoothquant', 'gptq', 'quantvla', 'qvla', 'eaqvla'}:
            assert cmd[cmd.index('--quant-calibration') + 1] == job['quant_calibration']
            assert job['quant_calibration'].endswith('openvla_spatial_calib_512.pt')
            assert any(reason.startswith(f'{mid}_calibration_missing:') for reason in preflight_job(job))
        else:
            assert '--quant-calibration' not in cmd


def test_v7_demo_static_contract():
    import re

    root = Path(__file__).resolve().parents[1]
    static, demo = root / 'src/embodiq/web/static', root / 'demo'
    for asset in ('app.js', 'style.css'):
        assert (static / asset).read_bytes() == (demo / asset).read_bytes()
    index = (static / 'index.html').read_text(encoding='utf-8')
    demo_index = (demo / 'index.html').read_text(encoding='utf-8')
    assert demo_index == index.replace(
        '  <script defer src="./app.js',
        '  <script defer src="./demo-data.js?v=78"></script>\n'
        '  <script defer src="./demo.js?v=78"></script>\n'
        '  <script defer src="./app.js',
    )
    script = (static / 'app.js').read_text(encoding='utf-8')
    css = (static / 'style.css').read_text(encoding='utf-8')
    assert '<i class="loss-line"></i>退化率 (n10 / FP16 成功)' in script
    for name in ('loss-line', 'plot-loss-halo', 'plot-loss', 'plot-loss-hit'):
        assert f'class="{name}"' in script and f'.{name} {{' in css
    assert 'id="overview-tooltip" role="tooltip" hidden' in script
    assert 'plot-meta' not in script + css
    assert '* 仅测 Long (10 任务)' in script
    assert '4 类任务集 × 每类 10 个任务 × 每任务 50 种初态 = 2,000 局' in index
    assert 'aria-label="对比任务集"' in index and '按实测退化率对比门限判定' in index
    assert all(term not in index + script for term in ('四套件', '样本不足', '退化超限', '仅测子集'))
    needed_ids = set(re.findall(r"""\$\(['"]([^'"]+)['"]\)""", script))
    assert {'category-pills', 'context-tabs', 'board-overview-chart', 'scale', 'hero-toggle',
            'hero-sample-pills', 'hero-sim-title', 'hero-method-cards',
            'precision-lattice', 'matrix-controls', 'board-search', 'model-select', 'filter-popover'} <= needed_ids
    assert index.count('class="toolbar"') == 1
    for label in ('具身模型量化评测排行榜', '不同具身模型与基准上，', '量化方法到底表现如何。',
                  '闭环仿真对照回放', '跨模型矩阵', '两两逐局对比',
                  '资源—成功率 Pareto 前沿', '推理延迟与显存占用'):
        assert label in index
    for old in ('主成功率', '配对四象限', '允许退化 ≤', '退化判定', '正在载入仿真轨迹', '左右滑动查看'):
        assert old not in index + script
    for folder in (static, demo):
        html = (folder / 'index.html').read_text(encoding='utf-8')
        ids = re.findall(r"""\bid=["']([^"']+)["']""", html)
        assert needed_ids <= set(ids)
        assert len(ids) == len(set(ids))
        assert all(f'href="#{view}"' in html for view in ('leaderboard', 'create', 'runs', 'assets'))
        assert not re.search(r"""\b(?:style|onclick)\s*=\s*['"]""", html + script, re.I)
        assert './style.css?v=78' in html and './app.js?v=78' in html
        assert set(re.findall(r'\?v=(\d+)', html)) == {'78'}
        assert 'id="theme-select" aria-label="视觉主题"' in html
        themes = html.split('id="theme-select"', 1)[1].split('</select>', 1)[0]
        assert re.findall(r'<option value="([^"]+)">', themes) == [
            'blueprint', 'industrial', 'acid', 'pixel', 'brutal', 'sketch',
        ]
        assert all(f'data-category="{key}"' in html for key in ('', 'vla_native', 'llm_ptq', 'industrial'))
    snapshot = (demo / 'demo-data.js').read_text(encoding='utf-8')
    data = json.loads(snapshot.removeprefix('window.EMBODIQ_DEMO = ').rstrip(';\n'))
    assert data['read_only'] is True
    catalog = data['leaderboard']['suite_catalog']
    for tab in catalog['tabs']:
        for row in tab['rows']:
            paired = row['paired']
            if row['is_baseline'] or not paired or paired['gate']['status'] == 'invalid':
                continue
            wins = paired['n11'] + paired['n10']
            for gate in paired['gates_by_limit'].values():
                if wins:
                    assert gate['status'] == ('fail' if paired['n10'] / wins > gate['limit'] else 'pass')
                    assert gate['ucb95'] is not None
                else:
                    assert gate['label'] == '基线 0 胜局'
    assert len(catalog['tabs']) == catalog['summary']['n_benchmarks'] == 10
    assert len(catalog['methods']) == catalog['summary']['n_methods'] >= 13
    caps = data['capabilities']
    assert len([k for k, status in caps['methods'].items() if status == 'ready']) == 13
    assert set(caps['quant_methods']) == {m['id'] for m in caps['method_catalog']}


def test_category_query_and_external_submission_roundtrip(http, app, tmp_path):
    app._results_root = tmp_path / 'results'
    submission = {
        'schema': 'closed_loop_v1', 'model': 'Policy', 'benchmark': 'RoboDojo',
        'task_suite': 'robodojo_realeval18', 'source': 'local',
        'groups': {
            'fp16': {'n': 18, 'success': 16, 'sr': 16/18},
            'quantvla': {'n': 18, 'success': 15, 'sr': 15/18, 'suite_scores': {'precision': .75, 'memory': None}},
            'hqq': {'n': 18, 'success': 14, 'sr': 14/18},
        },
        'paired_comparisons': {'quantvla': {'n11': 15, 'n10': 1, 'n01': 0, 'n00': 2},
                               'hqq': {'n11': 14, 'n10': 2, 'n01': 0, 'n00': 2}},
    }
    status, _ = http('/api/plugins', {'name': 'closed_loop_arm.json', 'content': json.dumps(submission)})
    assert status == 201
    status, board = http('/api/leaderboard?method_category=vla_native')
    assert status == 200
    entry, = board['entries']
    assert entry['method_id'] == 'quantvla' and entry['method_category'] == 'vla_native'
    assert entry['paired']['gate']['label'] == '退化超 5%'
    _, relaxed = http('/api/leaderboard?method_category=vla_native&risk_limit=0.10')
    gate = relaxed['entries'][0]['paired']['gate']
    assert gate['label'] == '通过' and gate['crr'] == 1/16 and gate['ucb95'] > .10
    tab = board['suite_catalog']['tabs'][2]
    assert tab['id'] == 'robodojo' and not tab['open_submission']
    assert tab['rows'][1]['suite_scores'] == {'precision': {'sr': .75}}
    assert tab['rows'][1]['paired']['n10'] == 1
    detail = http('/api/reports/closed_loop_arm')[1]
    assert [e['method_category'] for e in detail['entries']] == ['baseline', 'vla_native', 'industrial']
