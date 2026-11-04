"""Episode browsing and recorded-failure playback over HTTP."""
import json
from pathlib import Path

import imageio
import numpy as np
import pytest

from embodiq import pipeline as p
from embodiq.web.server import APIError
from test_pipeline import backend, config  # noqa: F401  (fixture)
from test_web import app, http  # noqa: F401  (fixtures)


def recorded_run(app, tmp_path):
    """A finished run whose first rtn episode on task 0 carries a recording."""
    cfg = json.loads(Path(app.config).read_text())
    root, _ = p.create_pipeline(cfg, app.root)
    assert p.execute_pipeline(root) == 0
    plan = p.read(root / 'plan.json')
    job = next(j for j in plan['jobs'] if j['quant'] == 'rtn')
    base = root / 'results' / 'rtn' / job['model'] / job['suite']
    result = next(base.rglob('*_task0_results.json'))
    d = json.loads(result.read_text())
    ep = d['episodes'][0]
    ep['status'] = 'timeout'
    stem = Path('episodes') / job['suite'] / 'task0' / 'ep000'
    (base / stem).parent.mkdir(parents=True)
    with imageio.get_writer(base / stem.with_suffix('.mp4'), fps=20, codec='libx264',
                            pixelformat='yuv420p', macro_block_size=16) as w:
        for i in range(10):
            w.append_data(np.full((64, 128, 3), 20 * i, np.uint8))
    actions = np.zeros((30, 7), np.float32)
    actions[10:, 6] = 1.0
    actions[:10, 6] = -1.0
    with open(base / stem.with_suffix('.npz'), 'wb') as f:
        np.savez(f, actions=actions, query_t=np.arange(30, dtype=np.int32),
                 query_latency_s=np.full(30, .2), num_valid=np.ones(30, np.int32))
    ep['aux']['recording'] = {
        'video': str(stem.with_suffix('.mp4')), 'video_sha256': p.digest(base / stem.with_suffix('.mp4')),
        'trace': str(stem.with_suffix('.npz')), 'trace_sha256': p.digest(base / stem.with_suffix('.npz')),
        'fps': 20, 'status': 'timeout'}
    result.write_text(json.dumps(d))
    return root.name, job, base, stem


def test_list_filters_and_marks_recordings(app, tmp_path, backend):  # noqa: F811
    run_id, job, *_ = recorded_run(app, tmp_path)
    everything = app.episodes(run_id, {})
    assert everything['n'] == 2 * 10 * 50
    failed = app.episodes(run_id, {'status': ['failed']})
    assert failed['n'] == 1 and failed['episodes'][0]['recorded'] and failed['episodes'][0]['has_video']
    # outcome counts ignore the filters, so an empty list can say "nothing failed"
    counts = {c['method']: c for c in failed['counts']}
    assert (counts['rtn']['total'], counts['rtn']['failed'], counts['rtn']['failed_recorded']) == (500, 1, 1)
    assert (counts['fp16']['success'], counts['fp16']['failed']) == (500, 0)
    assert app.episodes(run_id, {'recorded': ['1'], 'method': ['fp16']})['n'] == 0
    with pytest.raises(APIError):
        app.episodes(run_id, {'status': ['exploded']})
    with pytest.raises(APIError):
        app.episodes(run_id, {'bogus': ['1']})


def test_trace_summary_reports_gripper_flips(app, tmp_path, backend):  # noqa: F811
    run_id, job, *_ = recorded_run(app, tmp_path)
    detail = app.episode(run_id, job['model'], 'rtn', job['suite'], 0, 0)
    assert detail['status'] == 'timeout' and detail['has_video']
    assert len(detail['actions']) == 30 and detail['gripper_flips'] == [10]
    assert detail['query_ms'][0] == pytest.approx(200)
    with pytest.raises(APIError) as exc:
        app.episode(run_id, job['model'], 'rtn', job['suite'], 0, 1)
    assert exc.value.status == 404  # not recorded


def test_tampered_or_escaping_recordings_are_refused(app, tmp_path, backend):  # noqa: F811
    run_id, job, base, stem = recorded_run(app, tmp_path)
    (base / stem.with_suffix('.mp4')).write_bytes(b'swapped')
    with pytest.raises(APIError) as exc:
        app.episode_video(run_id, job['model'], 'rtn', job['suite'], 0, 0)
    assert exc.value.status == 409
    result = next(base.rglob('*_task0_results.json'))
    d = json.loads(result.read_text())
    d['episodes'][0]['aux']['recording']['trace'] = '../../../../plan.json'
    result.write_text(json.dumps(d))
    with pytest.raises(APIError) as exc:
        app.episode(run_id, job['model'], 'rtn', job['suite'], 0, 0)
    assert exc.value.status == 400


def test_video_streams_with_ranges(app, http, tmp_path, backend):  # noqa: F811
    run_id, job, base, stem = recorded_run(app, tmp_path)
    url = f"/api/runs/{run_id}/episodes/{job['model']}/rtn/{job['suite']}/0/0/video"
    status, listing = http(f'/api/runs/{run_id}/episodes?status=failed')
    assert status == 200 and listing['n'] == 1
    status, data = http(url)
    full = (base / stem.with_suffix('.mp4')).read_bytes()
    assert status == 200 and data == full
    status, part = http(url, headers={'Range': 'bytes=0-99'})
    assert status == 206 and part == full[:100]
    status, tail = http(url, headers={'Range': 'bytes=-10'})
    assert status == 206 and tail == full[-10:]
    status, _ = http(url, headers={'Range': f'bytes={len(full) + 5}-'})
    assert status == 416
    status, _ = http(f"/api/runs/{run_id}/episodes/{job['model']}/rtn/{job['suite']}/0/0/../../x")
    assert status in (400, 404)


def test_record_mode_flows_from_request_to_plan(app):  # noqa: F811
    from test_web import body
    assert app.preview(body(record='failures'))['record'] == 'failures'
    assert app.preview(body())['record'] == 'off'
    with pytest.raises(APIError):
        app.preview(body(record='sometimes'))


def test_rescue_result_and_takeover_video(app, http, tmp_path, backend):  # noqa: F811
    import shutil
    run_id, job, base, stem = recorded_run(app, tmp_path)
    result = next(base.rglob('*_task0_results.json'))
    recording = json.loads(result.read_text())['episodes'][0]['aux']['recording']
    branch = stem.with_name('ep000_takeover0012')
    shutil.copy(base / stem.with_suffix('.mp4'), base / branch.with_suffix('.mp4'))
    reference = stem.with_name('ep000_reference')
    for ext in ('.mp4', '.npz'):
        shutil.copy(base / stem.with_suffix(ext), base / reference.with_suffix(ext))
    rescue_path = base / 'rescue' / job['suite'] / 'task0_ep0.json'
    rescue_path.parent.mkdir(parents=True)
    doc = {'source': {'trace_sha256': recording['trace_sha256']}, 'category': 'critical_point',
           't_star': 12, 't_lost': 16, 'mode': 'bisect', 'tried': [{'t': 0, 'rescued': True}],
           'diagnosis': {'phase': 'holding', 'gripper_flip': True},
           'branch': {'video': str(branch.with_suffix('.mp4')),
                      'video_sha256': p.digest(base / branch.with_suffix('.mp4'))},
           'reference': {'video': str(reference.with_suffix('.mp4')), 'trace': str(reference.with_suffix('.npz')),
                         'video_sha256': p.digest(base / reference.with_suffix('.mp4')),
                         'trace_sha256': p.digest(base / reference.with_suffix('.npz')),
                         'fps': 20, 'status': 'success', 'env_steps': 30}}
    rescue_path.write_text(json.dumps(doc))
    detail = app.episode(run_id, job['model'], 'rtn', job['suite'], 0, 0)
    assert detail['rescue']['t_star'] == 12 and detail['rescue']['phase'] == 'holding'
    assert detail['rescue']['has_branch_video'] and detail['rescue']['has_reference']
    # the attribution's full FP16 episode stands in for an FP16 recording "record failures" never kept
    ref = app.episode_reference(run_id, job['model'], 'rtn', job['suite'], 0, 0)
    assert (ref['source'], ref['method'], ref['status'], ref['env_steps'], len(ref['actions'])) == ('reference', 'fp16', 'success', 30, 30)
    status, data = http(f"/api/runs/{run_id}/episodes/{job['model']}/rtn/{job['suite']}/0/0/reference-video")
    assert status == 200 and data == (base / reference.with_suffix('.mp4')).read_bytes()
    status, data = http(f"/api/runs/{run_id}/episodes/{job['model']}/rtn/{job['suite']}/0/0/takeover-video")
    assert status == 200 and data == (base / branch.with_suffix('.mp4')).read_bytes()
    # a rescue computed from a different trace is not shown
    doc['source']['trace_sha256'] = 'other'
    rescue_path.write_text(json.dumps(doc))
    assert app.episode(run_id, job['model'], 'rtn', job['suite'], 0, 0)['rescue'] is None
    with pytest.raises(APIError):
        app.episode_video(run_id, job['model'], 'rtn', job['suite'], 0, 0, source='branch')


def test_rescue_filter_and_summary(app, tmp_path, backend):  # noqa: F811
    run_id, job, base, stem = recorded_run(app, tmp_path)
    recording = json.loads(next(base.rglob('*_task0_results.json')).read_text())['episodes'][0]['aux']['recording']
    summary = app.rescue_summary(run_id)['groups']
    assert [(g['method'], g['recorded_failures'], g['analysed']) for g in summary] == [('rtn', 1, 0)]
    path = base / 'rescue' / job['suite'] / 'task0_ep0.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        'source': {'trace_sha256': recording['trace_sha256']}, 'suite': job['suite'],
        'category': 'critical_point', 't_star': 88, 't_lost': 96, 'episode_steps': 400,
        'tried': [{'t': 0, 'rescued': True}] * 16, 'transient': [[40, 40]],
        'diagnosis': {'phase': 'approach', 'gripper_flip': False, 'action_vs_reference': {'mean_abs_err': .045}}}))
    failed = app.episodes(run_id, {'status': ['failed'], 'rescue': ['critical_point']})['episodes']
    assert len(failed) == 1 and failed[0]['rescue'] == {'category': 'critical_point', 't_star': 88, 't_lost': 96}
    assert app.episodes(run_id, {'status': ['failed'], 'rescue': ['none']})['n'] == 0
    assert app.episodes(run_id, {'rescue': ['recoverable_to_end']})['n'] == 0
    with pytest.raises(APIError):
        app.episodes(run_id, {'rescue': ['bogus']})
    g = app.rescue_summary(run_id)['groups'][0]
    assert (g['analysed'], g['categories']['critical_point'], g['with_transient_window']) == (1, 1, 1)
    assert g['t_star_fraction_median'] == pytest.approx(.22) and g['phases']['approach'] == 1
    assert g['by_task'] == [{'task_id': 0, 'failures': 1, 'analysed': 1, 'critical_point': 1}]
    assert g['t_star_fractions'] == [pytest.approx(.22)]


def test_rescue_export_has_one_row_per_analysed_failure(app, http, tmp_path, backend):  # noqa: F811
    import csv
    import io
    run_id, job, base, stem = recorded_run(app, tmp_path)
    recording = json.loads(next(base.rglob('*_task0_results.json')).read_text())['episodes'][0]['aux']['recording']
    status, data = http(f'/api/runs/{run_id}/rescue-export.csv')
    assert status == 200 and list(csv.DictReader(io.StringIO(data.decode('utf-8-sig')))) == []
    path = base / 'rescue' / job['suite'] / 'task0_ep0.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        'source': {'trace_sha256': recording['trace_sha256']}, 'suite': job['suite'], 'task_description': '打开抽屉',
        'category': 'critical_point', 't_star': 88, 't_lost': 96, 'episode_steps': 400, 'mode': 'backward',
        'tried': [{'t': 0, 'rescued': True}] * 16, 'transient': [[40, 40]],
        'diagnosis': {'phase': 'approach', 'gripper_flip': False, 'action_vs_reference': {'mean_abs_err': .045}}}))
    status, data = http(f'/api/runs/{run_id}/rescue-export.csv')
    assert status == 200 and data.startswith('\ufeff'.encode())  # Excel reads the BOM as UTF-8
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    assert len(rows) == 1 and rows[0]['task_description'] == '打开抽屉'
    assert (rows[0]['method'], rows[0]['task_id'], rows[0]['episode_idx'], rows[0]['category']) == ('rtn', '0', '0', 'critical_point')
    assert float(rows[0]['t_star_fraction']) == pytest.approx(.22) and rows[0]['takeovers'] == '16'
    status, doc = http(f'/api/runs/{run_id}/rescue-export.json')  # the fixture parses JSON
    assert doc['schema'] == 'embodiq/rescue-export/1' and len(doc['episodes']) == 1 and doc['summary'][0]['analysed'] == 1


def test_rescue_job_start_preconditions_and_states(app, tmp_path, backend, monkeypatch):  # noqa: F811
    import sys
    from embodiq.web import server as srv
    from embodiq.web import rescue_worker as rw
    run_id, job, base, stem = recorded_run(app, tmp_path)
    root = app.root / run_id
    ask = dict(model=job['model'], method='rtn', suite=job['suite'], gpu=0)
    with pytest.raises(APIError) as exc:
        app.rescue_start(run_id, ask)
    assert exc.value.status == 409  # run was not recorded
    plan = p.read(root / 'plan.json')
    plan['config']['record'] = 'failures'
    (root / 'plan.json').write_text(json.dumps(plan))
    for bad, status in ((dict(ask, method='fp16'), 400), (dict(ask, gpu=-1), 400), (dict(ask, mode='bisect'), 400),
                        (dict(ask, extra=1), 400), (dict(ask, suite='libero_10'), 404)):
        with pytest.raises(APIError) as exc:
            app.rescue_start(run_id, bad)
        assert exc.value.status == status
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [123])
    monkeypatch.setattr(p, 'gpu_free_gib', lambda gpu: 2.0)
    with pytest.raises(APIError) as exc:
        app.rescue_start(run_id, ask)
    assert exc.value.status == 409  # GPU shared and too full for the reference model
    monkeypatch.setattr(p, 'gpu_free_gib', lambda gpu: 30.0)   # shared, but with room: allowed (below)
    launched = []

    class FakeProc:
        def __init__(self, cmd, **kw):
            launched.append(cmd)
        def wait(self):
            return 0
    real_popen = srv.subprocess.Popen
    monkeypatch.setattr(srv.subprocess, 'Popen', FakeProc)
    assert app.rescue_start(run_id, dict(ask, record_branch=True))['status'] == 'starting'
    monkeypatch.setattr(srv.subprocess, 'Popen', real_popen)  # same module the worker uses
    assert launched[0][2:4] == ['embodiq.web.rescue_worker', str(root)] and launched[0][-1] == '1'
    # the worker itself: state, log, exit status
    key = f"{job['model']}.rtn.{job['suite']}"
    assert rw.run(root, key, [sys.executable, '-c', 'print("takeover at 0")'], {}, {'model': job['model']}) == 0
    jobs = app.rescue_jobs(run_id)['jobs']
    assert jobs[0]['status'] == 'complete' and 'takeover at 0' in app.rescue_log(run_id, key)['text']
    assert rw.run(root, key, [sys.executable, '-c', 'raise SystemExit(3)'], {}, {}) == 3
    assert app.rescue_jobs(run_id)['jobs'][0]['status'] == 'failed'
    # a "running" state whose lock is free: the worker is gone
    paths = rw.job_paths(root, key)
    rw.write_state(paths['json'], {'status': 'running', 'pid': 99999999})
    assert app.rescue_jobs(run_id)['jobs'][0]['status'] == 'interrupted'
    paths['stop'].touch()
    assert app.rescue_jobs(run_id)['jobs'][0]['status'] == 'stopped'
    with pytest.raises(APIError):
        app.rescue_cancel(run_id, key)  # not running
    with pytest.raises(APIError):
        app.rescue_log(run_id, '../../plan')


def test_preview_estimates_time_and_flags_large_runs(app):
    from test_web import body
    from embodiq.web.server import SECONDS_PER_EPISODE, STAGE_OVERHEAD_S
    small = app.preview(body())  # 500 OpenVLA episodes: few episodes, but many hours
    assert small['episodes'] == 500
    assert small['estimated_seconds'] == 500 * SECONDS_PER_EPISODE['openvla'] + 2 * STAGE_OVERHEAD_S
    assert small['large']  # > 2 h
    big = app.preview(dict(body(), suites=['libero_spatial', 'libero_object', 'libero_goal', 'libero_10'], methods=['fp16', 'rtn']))
    assert big['episodes'] == 4000 and big['large'] and big['estimated_seconds'] > small['estimated_seconds']


def test_rename_and_delete_run(app, tmp_path, backend):  # noqa: F811
    run_id, job, base, stem = recorded_run(app, tmp_path)
    root = app.root / run_id
    assert app.status(run_id)['name'] == ''
    assert app.rename(run_id, {'name': '  量化\x07 对比\n第一轮 '})['name'] == '量化 对比 第一轮'
    assert (root / 'meta.json').is_file() and p.digest(root / 'plan.json')  # plan untouched
    for bad in ({'name': 'x' * 61}, {'name': 3}, {'title': 'x'}):
        with pytest.raises(APIError):
            app.rename(run_id, bad)
    with pytest.raises(APIError) as exc:
        app.delete(run_id, {'confirm': run_id[:-1]})
    assert exc.value.status == 400
    with p.lock(root / '.controller.lock'):
        with pytest.raises(APIError) as exc:
            app.delete(run_id, {'confirm': run_id})
        assert exc.value.status == 409
    (root / 'rescue_jobs').mkdir(exist_ok=True)
    with p.lock(root / 'rescue_jobs/x.y.z.lock'):
        with pytest.raises(APIError) as exc:
            app.delete(run_id, {'confirm': run_id})
        assert exc.value.status == 409
    out = app.delete(run_id, {'confirm': run_id})
    assert out['deleted'] and (app.root / '.trash' / run_id / 'run.json').is_file() and not root.exists()
    assert run_id not in [r['run_id'] for r in app.runs()['runs']]
    with pytest.raises(APIError) as exc:
        app.status(run_id)
    assert exc.value.status == 404


def test_episode_list_pages_and_rereads_only_changed_files(app, tmp_path, backend, monkeypatch):  # noqa: F811
    from embodiq.web import server as srv
    run_id, job, base, stem = recorded_run(app, tmp_path)
    everything = app.episodes(run_id, {})
    first = app.episodes(run_id, {'limit': ['3']})
    second = app.episodes(run_id, {'limit': ['3'], 'offset': ['3']})
    assert first['n'] == second['n'] == everything['n'] and (first['offset'], second['offset']) == (0, 3)
    assert first['episodes'] + second['episodes'] == everything['episodes'][:6]
    for bad in ({'limit': ['0']}, {'limit': ['5000']}, {'offset': ['-1']}, {'offset': ['x']}):
        with pytest.raises(APIError):
            app.episodes(run_id, bad)
    reads = []
    real = srv._episode_index
    monkeypatch.setattr(srv, '_episode_index', lambda path: reads.append(path) or real(path))
    srv.FILES.items.clear()
    app.episodes(run_id, {})
    n_files = len(reads)
    app.episodes(run_id, {})
    assert len(reads) == n_files                       # unchanged files come from the cache
    result = next(base.rglob('*_task0_results.json'))
    d = json.loads(result.read_text())
    d['episodes'][0]['status'] = 'timeout' if d['episodes'][0]['status'] == 'success' else 'success'
    result.write_text(json.dumps(d))
    assert app.episodes(run_id, {})['episodes'] != everything['episodes'] and len(reads) == n_files + 1


def test_recording_cleanup_by_scope_keeps_results(app, tmp_path, backend):  # noqa: F811
    import shutil
    run_id, job, base, stem = recorded_run(app, tmp_path)
    root = app.root / run_id
    result = next(base.rglob('*_task0_results.json'))
    d = json.loads(result.read_text())
    ok = stem.with_name('ep001')  # a recorded success next to the recorded failure
    for ext in ('.mp4', '.npz'):
        shutil.copy(base / stem.with_suffix(ext), base / ok.with_suffix(ext))
    d['episodes'][1]['status'] = 'success'
    d['episodes'][1]['aux']['recording'] = {**d['episodes'][0]['aux']['recording'], 'status': 'success',
                                            'video': str(ok.with_suffix('.mp4')), 'trace': str(ok.with_suffix('.npz'))}
    result.write_text(json.dumps(d))
    usage = app.recording_usage(run_id)['usage']
    assert (usage['success']['episodes'], usage['failed_other']['episodes']) == (1, 1)
    with pytest.raises(APIError):
        app.prune_recordings(run_id, {'scope': 'success', 'confirm': 'wrong'})
    with pytest.raises(APIError):
        app.prune_recordings(run_id, {'scope': 'everything', 'confirm': run_id})
    out = app.prune_recordings(run_id, {'scope': 'success', 'confirm': run_id})
    assert out['removed_episodes'] == 1 and out['freed_bytes'] > 0
    assert not (base / ok.with_suffix('.mp4')).exists() and (base / stem.with_suffix('.mp4')).exists()
    assert out['usage']['success']['episodes'] == 0 and out['cleanups'][0]['scope'] == 'success'
    # the attributed failure survives "keep_attributed", the other does not
    rescue = base / 'rescue' / job['suite'] / 'task0_ep0.json'
    rescue.parent.mkdir(parents=True)
    rescue.write_text(json.dumps({'source': {'trace_sha256': d['episodes'][0]['aux']['recording']['trace_sha256']},
                                  'category': 'critical_point', 't_star': 4, 't_lost': 6, 'episode_steps': 30,
                                  'tried': [], 'diagnosis': {'phase': 'approach'}}))
    assert app.prune_recordings(run_id, {'scope': 'keep_attributed', 'confirm': run_id})['removed_episodes'] == 0
    app.prune_recordings(run_id, {'scope': 'all', 'confirm': run_id})
    assert not (base / stem.with_suffix('.mp4')).exists() and rescue.is_file()   # the conclusion stays
    rows = app.episodes(run_id, {'status': ['failed']})['episodes']
    assert rows[0]['recording_cleaned'] and not rows[0]['recorded']
    assert app.rescue_summary(run_id)['groups'][0]['analysed'] == 1
    with pytest.raises(APIError) as exc:
        app.episode(run_id, job['model'], 'rtn', job['suite'], 0, 0)
    assert exc.value.status == 410
    assert p.read(result)['episodes'][0]['status'] == 'timeout'                    # results untouched
    with p.lock(root / '.controller.lock'):
        with pytest.raises(APIError) as exc:
            app.prune_recordings(run_id, {'scope': 'all', 'confirm': run_id})
        assert exc.value.status == 409


def test_attribution_skips_failures_whose_recording_was_cleaned(tmp_path):
    from embodiq.entry.rescue import failed_episodes
    rollout = tmp_path / 'rollout'
    (rollout / 'libero_goal').mkdir(parents=True)
    rec = lambda i: {'trace': f'episodes/libero_goal/task0/ep00{i}.npz', 'trace_sha256': 'x'}
    (rollout / 'libero_goal' / 'gpu0_task0_results.json').write_text(json.dumps({'task_id': 0, 'episodes': [
        {'episode_idx': i, 'status': 'timeout', 'aux': {'recording': rec(i)}} for i in range(2)]}))
    (rollout / rec(1)['trace']).parent.mkdir(parents=True)
    (rollout / rec(1)['trace']).write_bytes(b'kept')
    assert [ep['episode_idx'] for _, _, ep, _ in failed_episodes(rollout, 'libero_goal', None, None)] == [1]


def test_summary_merges_runs_pairs_with_fp16_and_reports_conflicts(app, http, tmp_path, backend):  # noqa: F811
    cfg = json.loads(Path(app.config).read_text())
    runs = []
    for _ in range(2):
        root, _ = p.create_pipeline(cfg, app.root)
        assert p.execute_pipeline(root) == 0
        runs.append(root.name)
    tampered, *_ = recorded_run(app, tmp_path)   # edits results after its report: fails the integrity check
    status, doc = http(f'/api/summary?runs={runs[0]},{runs[1]},{tampered}')
    assert status == 200
    by = {(r['model'], r['method']): r for r in doc['rows']}
    rtn = next(iter(by[('openvla', 'rtn')]['suites'].values()))
    assert rtn['run_id'] == runs[0] and rtn['paired_n'] == 500 and rtn['delta_pts'] == 0 and rtn['p_value'] == 1
    assert 'delta_pts' not in next(iter(by[('openvla', 'fp16')]['suites'].values()))
    assert doc['conflicts'] and all(c['used'] == runs[0] and c['ignored'] == runs[1] for c in doc['conflicts'])
    assert [s['run_id'] for s in doc['skipped']] == [tampered]
    assert http('/api/summary?runs=')[0] == 400
