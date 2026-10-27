"""Real HTTP uploads and frozen run selection; no model or GPU is loaded."""
import hashlib
import io
import json
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

import pytest

from embodiq import pipeline as p
from embodiq.config import build_plan
from embodiq.web.assets import AssetError, AssetStore, CHUNK_BYTES
from embodiq.web.server import Server
from test_web import app, body, cpu_worker, wait_until


@pytest.fixture
def transport(app):
    with Server(('127.0.0.1', 0), app) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def request(path, payload=None, headers=None):
            raw = isinstance(payload, bytes)
            data = payload if raw else json.dumps(payload).encode() if payload is not None else None
            h = {'Content-Type': 'application/octet-stream' if raw else 'application/json',
                 'X-Embodiq-Token': app.token, **(headers or {})}
            req = Request(f'http://127.0.0.1:{server.server_port}{path}', data=data, headers=h)
            try:
                response = build_opener(ProxyHandler({})).open(req, timeout=20)
            except HTTPError as exc:
                response = exc
            with response:
                return response.status, json.loads(response.read())
        yield request
        server.shutdown()
        thread.join(timeout=5)


def checkpoint_files(suite='libero_spatial'):
    return {'config.json': json.dumps({'model_type': 'openvla'}).encode(),
            'preprocessor_config.json': b'{}', 'tokenizer_config.json': b'{}',
            'tokenizer.json': b'{}', 'dataset_statistics.json': json.dumps({suite: {}}).encode(),
            'model.safetensors': b'tensor fixture, not a GPU-compatible model'}


def upload(transport, files=None, **kwargs):
    files = files if files is not None else checkpoint_files()
    metadata = dict(name='自定义权重', kind='checkpoint', family='openvla',
                    suites=['libero_spatial'], files=[{'path': n, 'size': len(v)} for n, v in files.items()])
    metadata.update(kwargs)
    status, record = transport('/api/assets', metadata)
    assert status == 201, record
    for index, data in enumerate(files.values()):
        for offset in range(0, len(data), CHUNK_BYTES):
            status, ack = transport(f'/api/assets/{record["id"]}/files/{index}?offset={offset}', data[offset:offset+CHUNK_BYTES])
            assert status == 200 and ack['uploaded'] == min(len(data), offset+CHUNK_BYTES)
    return transport(f'/api/assets/{record["id"]}/complete', {})[1]


def test_upload_sha_list_and_restart(transport, app):
    files = checkpoint_files()
    files['model.safetensors'] = b'x' * (CHUNK_BYTES+7)
    doc = upload(transport, files)
    assert doc['status'] == 'ready' and doc['file_count'] == len(files)
    store = AssetStore(app.assets.root)
    full = store.read(doc['id'])
    assert full['files'][-1]['sha256'] == hashlib.sha256(files['model.safetensors']).hexdigest()
    listing = transport('/api/assets')[1]
    assert listing['assets'][0]['sha256'] == doc['sha256']
    assert listing['reserved_bytes'] == sum(len(value) for value in files.values())
    assert listing['available_bytes'] + listing['reserved_bytes'] == listing['limit_bytes']
    detail = transport(f'/api/assets/{doc["id"]}')[1]
    assert all(r['uploaded'] == r['size'] for r in detail['files'])
    assert 'entry' not in detail  # no internal server paths in the catalog
    assert transport(f'/api/assets/{doc["id"]}/files/0?offset=0', b'x')[0] == 409
    assert transport(f'/api/assets/{doc["id"]}/cancel', {})[0] == 409


@pytest.mark.parametrize('name', ['../a', '/tmp/a', 'a/../b', 'a//b', 'a/./b', 'C:/a', 'a\\b', 'a\x00b'])
def test_reject_path_escape(transport, app, name):
    status, _ = transport('/api/assets', dict(name='bad', kind='model_code', family='custom',
                         files=[{'path': name, 'size': 1}]))
    assert status == 400 and not app.assets.root.exists()


def test_resume_offset_incomplete_cancel_and_quota(transport, app):
    metadata = dict(name='partial', kind='quant_code', family='custom', files=[{'path': 'a.py', 'size': 6}])
    _, record = transport('/api/assets', metadata)
    route = f'/api/assets/{record["id"]}'
    assert transport(route+'/files/0?offset=0', b'abc') == (200, {'uploaded': 3})
    assert transport(route+'/files/0?offset=0', b'abc')[0] == 409
    assert transport(route+'/complete', {})[0] == 409
    assert transport(route)[1]['files'][0]['uploaded'] == 3
    assert transport(route+'/files/0?offset=3', b'defgh')[0] == 409
    app.assets.limit = 7
    assert transport('/api/assets')[1]['reserved_bytes'] == 6
    assert transport('/api/assets')[1]['available_bytes'] == 1
    assert transport('/api/assets', metadata)[0] == 413
    assert transport(route+'/cancel', {})[0] == 200
    assert transport('/api/assets')[1]['assets'] == []
    assert transport('/api/assets')[1]['reserved_bytes'] == 0
    assert transport('/api/assets')[1]['available_bytes'] == 7
    assert not (app.assets.path(record['id']) / 'files').exists()
    assert transport('/api/assets', metadata)[0] == 201


def test_interrupted_stream_rolls_back_and_symlink_rejected(app):
    record = app.assets.create(dict(name='partial', kind='quant_code', family='custom',
                                   files=[{'path': 'x.py', 'size': 10}]))
    with pytest.raises(AssetError):
        app.assets.append(record['id'], 0, 0, io.BytesIO(b'123'), 10)
    assert app.assets.describe(app.assets.read(record['id']), details=True)['files'][0]['uploaded'] == 0
    path = app.assets.path(record['id']) / 'files/x.py'
    path.unlink()
    path.symlink_to(app.config)
    with pytest.raises(AssetError):
        app.assets.append(record['id'], 0, 0, io.BytesIO(b'a'), 1)


@pytest.mark.parametrize('headers', [{'X-Embodiq-Token': ''}, {'Origin': 'http://evil.test'}, {'Host': 'evil.test'}])
def test_raw_upload_auth_and_origin(transport, headers):
    assert transport('/api/assets/'+'a'*32+'/files/0?offset=0', b'x', headers)[0] == 403


def test_raw_upload_limits(transport):
    assert transport('/api/assets/'+'a'*32+'/files/0?offset=0', b'x', {'Content-Length': str(CHUNK_BYTES+1)})[0] == 413
    assert transport('/api/assets/'+'a'*32+'/files/0?offset=-1', b'x')[0] == 400
    assert transport('/api/assets', {'x': 'a'*20000})[0] == 400
    assert transport('/api/preview', {'x': 'a'*20000})[0] == 400  # normal JSON limit unchanged


def test_uploaded_code_is_never_executed_or_scheduled(transport, app, tmp_path):
    marker = tmp_path / 'must-not-exist'
    doc = upload(transport, {'method.py': f'open({str(marker)!r},"w").write("executed")'.encode()},
                 kind='quant_code', family='custom', suites=[])
    assert doc['status'] == 'pending' and not marker.exists()
    request = body(); request['weights'] = {'openvla': {'libero_spatial': doc['id']}}
    assert transport('/api/preview', request)[0] == 400
    request.pop('weights'); request['methods'] = ['hsa']  # a pending method: refused, never run
    assert transport('/api/runs', request)[0] == 400
    assert not list(app.root.iterdir()) and not marker.exists()


def test_missing_files_and_shards_are_not_selectable(transport):
    doc = upload(transport, {'model.safetensors': b'weights'})
    assert doc['status'] == 'incomplete' and '缺少文件' in doc['messages'][0]
    files = checkpoint_files()
    files['model.safetensors.index.json'] = json.dumps({'weight_map': {'tensor': '../outside.safetensors'}}).encode()
    doc = upload(transport, files)
    assert doc['status'] == 'incomplete'


def test_frozen_checkpoint_used_by_rollout_resource_and_report(transport, app, cpu_worker):
    doc = upload(transport)
    request = body(); request['weights'] = {'openvla': {'libero_spatial': doc['id']}}
    assert transport('/api/preview', request)[0] == 200
    code, run = transport('/api/runs', request)
    assert code == 202, run
    assert run['weight_sources'] == [{'model': 'openvla', 'suite': 'libero_spatial',
                                      'asset_id': doc['id'], 'name': doc['name']}]
    root = app.path(run['run_id'])
    plan = p.read(root / 'plan.json')
    selected = str(app.assets.path(doc['id']) / 'files')
    assert plan['jobs'][0]['checkpoint'] == selected
    assert plan['config']['uploaded_assets'][doc['id']]['sha256'] == doc['sha256']
    for stage in plan['stages']:
        _, env = p.stage_command(root, plan, stage, 0)
        assert env['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] == '1'
        assert 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD' not in env
    wait_until(lambda: not app.status(run['run_id'])['active'])
    assert app.status(run['run_id'])['phase'] == 'complete'
    assert transport(f'/api/runs/{run["run_id"]}/report')[0] == 200


def test_suite_mapping_and_default_are_independent(transport, app):
    doc = upload(transport)
    cfg = p.prepare_config(app.config)
    cfg['benchmark']['suites'] = ['libero_spatial', 'libero_object']
    original = cfg['models']['openvla']['checkpoint']
    app.assets.apply(cfg, {'openvla': {'libero_spatial': doc['id']}})
    jobs = build_plan(cfg)
    assert jobs[0]['checkpoint'] != original and jobs[1]['checkpoint'] == original
    with pytest.raises(AssetError):
        app.assets.apply(cfg, {'openvla': {'libero_object': doc['id']}})


def test_binding_checks_sealed_upload_hashes_before_first_run(transport, app, tmp_path, monkeypatch):
    doc = upload(transport)
    cfg = p.prepare_config(app.config)
    app.assets.apply(cfg, {'openvla': {'libero_spatial': doc['id']}})
    inputs = tmp_path / 'inputs.json'
    inputs.write_text(json.dumps({'tasks': [], 'manifest_sha256': hashlib.sha256(b'[]').hexdigest()}))
    episodes = tmp_path / 'episodes.json'; episodes.write_text('{"tasks": []}')
    root = tmp_path / 'binding'; root.mkdir()
    plan = dict(config=cfg, jobs=build_plan(cfg), resource_inputs_source=str(inputs), episode_source=str(episodes))
    for job in plan['jobs']:
        job['python'] = sys.executable
    (root / 'plan.json').write_text(json.dumps(plan))
    monkeypatch.setattr(p, '_source_files', lambda _: set())
    monkeypatch.setattr(p.subprocess, 'check_output', lambda *a, **k: '{}')
    assert p.bind_inputs(root, plan)
    (app.assets.path(doc['id']) / 'files/model.safetensors').write_bytes(b'changed after upload')
    with pytest.raises(ValueError, match='uploaded checkpoint file changed'):
        p.bind_inputs(root, plan)


def test_fastwam_ckpt_and_stats_and_custom_registration(transport, app):
    files = {'release.pt': b'non-executable tensor fixture', 'release_dataset_stats.json': b'{"action": {}}'}
    doc = upload(transport, files, family='fastwam')
    assert doc['status'] == 'ready'
    cfg = p.prepare_config(p.ROOT / 'configs/stage_fp16_rtn.json', models=['fastwam'], suites=['libero_spatial'])
    app.assets.apply(cfg, {'fastwam': {'libero_spatial': doc['id']}})
    job = build_plan(cfg)[0]
    assert job['checkpoint'].endswith('release.pt') and job['dataset_stats'].endswith('release_dataset_stats.json')
    assert job['safe_weight_loading']
    doc = upload(transport, {'custom.ckpt': b'weight'}, family='custom')
    assert doc['status'] == 'pending'
