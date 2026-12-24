pytest_plugins = ["test_web"]
import json
from pathlib import Path

from test_web import body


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


def test_plugin_upload_registers_and_publishes_all_formats(http, app, tmp_path):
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
