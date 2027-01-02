"""Tests for Python single-source leaderboard and report aggregation."""
from __future__ import annotations

import json
from pathlib import Path

from embodiq.core.leaderboard import (
    METHOD_REGISTRY,
    MODEL_NAMES,
    _clean_benchmark,
    _model_family,
    build_leaderboard,
    build_report,
    clopper_pearson_ucb95,
    compare_report_methods,
    filter_leaderboard,
    risk_gate,
    wilson_ci95,
)


NEW_METHODS = {'quantvla', 'qvla', 'eaqvla', 'quarot', 'nf4', 'hqq'}


def test_model_families_and_display_names():
    for family, display, checkpoint in (
        ('openvla_oft', 'OpenVLA-OFT', 'openvla-7b-oft-finetuned-libero-10'),
        ('openvla', 'OpenVLA-7B', 'openvla-7b-finetuned-libero-10'),
        ('pi05', 'π0.5', 'lerobot/pi0.5_libero'),
        ('pi0_fast', 'π0-FAST', 'physical-intelligence/pi0fast_libero'),
        ('pi0', 'π0', 'lerobot/pi_0_libero'),
        ('smolvla', 'SmolVLA', 'lerobot/smolvla_base'),
        ('xvla', 'X-VLA', 'lerobot/xvla-libero'),
        ('molmoact2', 'MolmoAct2', 'allenai/MolmoAct2-7B'),
        ('molmoact', 'MolmoAct', 'allenai/MolmoAct-7B'),
        ('spatialvla', 'SpatialVLA', 'SpatialVLA-4B'),
        ('cogact2', 'CogACT2', 'CogACT/CogACT2-Base'),
        ('cogact', 'CogACT', 'CogACT-Base'),
        ('xiaomi_robotics', 'Xiaomi-Robotics-1', 'XiaomiRobotics/Xiaomi-Robotics-1'),
        ('falcon', 'FALCON', 'FALCON-7B'),
        ('evo1', 'Evo-1', 'evo-1-libero'),
        ('groot', 'GR00T-N1.7', 'nvidia/GR00T-N1.7-3B'),
        ('wall_x', 'Wall-X', 'WallX-libero'),
        ('lingbot', 'LingBot-VLA-2', 'Robbyant/lingbot-vla-2'),
    ):
        assert _model_family(checkpoint) == family
        assert _model_family(f'closed_loop_{family}_long') == family
        assert _model_family(display) == family
        assert MODEL_NAMES[family] == display


def test_model_family_aliases_and_boundaries():
    for alias in ('pi0fast', 'pi0_fast', 'pi0-fast', 'pi_0_FAST', 'π0-FAST'):
        assert _model_family(f'pi0/{alias}_libero') == 'pi0_fast'
    assert _model_family('pi0/pi0.5') == 'pi05'
    assert _model_family('closed_loop_openvla7b_long') == 'openvla'
    assert _model_family('closed_loop_cogact_2_long') == 'cogact2'
    for unrelated in ('cogact20', 'pi0fastest', 'falconer', 'evo10', 'wall_xl'):
        assert _model_family(unrelated) == unrelated


def test_2026_models_remain_distinct_in_catalog_and_report(tmp_path):
    families = ('cogact', 'cogact2', 'pi0', 'pi0_fast', 'pi05', 'molmoact', 'molmoact2',
                'xiaomi_robotics', 'falcon', 'evo1', 'groot', 'wall_x', 'lingbot')
    for family in families:
        doc = {
            'schema': 'closed_loop_v1', 'model': MODEL_NAMES[family], 'benchmark': 'LIBERO-Long',
            'task_suite': 'libero_10', 'groups': {'fp16': {'n': 10, 'success': 9, 'sr': .9}},
        }
        (tmp_path / f'closed_loop_{family}_long.json').write_text(json.dumps(doc))
    catalog = build_leaderboard(tmp_path)['suite_catalog']
    expected = {family: MODEL_NAMES[family] for family in families}
    assert sorted(expected.values()) == catalog['models']
    rows = catalog['tabs'][0]['rows']
    assert {row['model_family']: row['model'] for row in rows} == expected
    for row in rows:
        entry, = build_report(row['detail_report_id'], tmp_path)['entries']
        assert (entry['model'], entry['model_family']) == (row['model'], row['model_family'])


def test_exact_binomial_and_wilson_math():
    lo, hi = wilson_ci95(23, 36)
    assert 0.47 < lo < 0.49 and 0.77 < hi < 0.79
    assert clopper_pearson_ucb95(0, 59) <= 0.05
    assert risk_gate(0, 59)['status'] == 'pass'
    g = risk_gate(0, 23)
    assert g['ucb95'] == clopper_pearson_ucb95(0, 23) > 0.05
    assert g['status'] == 'pass' and g['label'] == '通过'


def test_measured_degradation_is_inclusive_and_unrounded():
    for percent in (2, 5, 10):
        limit = percent / 100
        at = risk_gate(percent, 100, limit)
        assert at['status'] == 'pass' and at['crr'] == limit < at['ucb95']
        assert f'≤ {percent}% 上限（95% 单侧上界' in at['tip']
        over = risk_gate(percent + 1, 100, limit)
        assert over['status'] == 'fail' and over['label'] == f'退化超 {percent}%'
        assert f'超出 {percent}% 上限（95% 单侧上界' in over['tip']
    assert risk_gate(100, 1999)['status'] == 'fail'
    for n10, wins in ((0, 0), (None, 5)):
        gate = risk_gate(n10, wins)
        assert (gate['status'], gate['label']) == ('insufficient', '基线 0 胜局')
        assert gate['crr'] is None and gate['ucb95'] is None
    invalid = risk_gate(0, 0, valid=False)
    assert (invalid['status'], invalid['label']) == ('invalid', '未配对')


def test_dynamic_discovery_auto_ingests_new_model_and_benchmark(tmp_path: Path):
    sample = {
        'schema': 'closed_loop_v1',
        'model': 'NewPolicy-3B',
        'benchmark': 'SIMPLER',
        'task_suite': 'simpler_widowx',
        'device': 'Jetson AGX Orin',
        'seed': 7,
        'groups': {
            'fp16': {'label': 'FP16', 'n': 100, 'success': 80, 'sr': 0.80, 'query_p50_ms': 42.0, 'weights_mib': 6000},
            'my_custom_w4': {'label': 'MyCustom W4', 'n': 100, 'success': 79, 'sr': 0.79, 'query_p50_ms': 28.0, 'weights_mib': 2100},
        },
        'paired_comparisons': {
            'my_custom_w4': {
                'n': 100, 'n11': 79, 'n10': 1, 'n01': 0, 'n00': 20,
                'delta_sr': -0.01, 'delta_ci95': [-0.03, 0.01], 'p_value': 1.0,
                'by_task': [{'task_id': 3, 'n10': 1}],
                'validation': {'status': 'VALID'},
            },
        },
    }
    (tmp_path / 'closed_loop_newpolicy_simpler.json').write_text(json.dumps(sample))

    board = build_leaderboard(tmp_path)
    assert board['schema_version'] == 'leaderboard.v1'
    assert board['filters']['models'] == ['NewPolicy-3B']
    assert board['filters']['benchmarks'] == ['SIMPLER']
    assert board['filters']['hardware'] == ['Jetson AGX Orin']
    assert len(board['entries']) == 2

    custom = next(e for e in board['entries'] if e['method_id'] == 'my_custom_w4')
    assert custom['method_label'] == 'MyCustom W4'
    assert custom['method_category'] == 'custom'
    tab = next(t for t in board['suite_catalog']['tabs'] if t['id'] == 'simpler')
    assert [r['method_category'] for r in tab['rows']] == ['baseline', 'custom']
    assert board['suite_catalog']['methods'][-1]['method_category'] == 'custom'
    assert (custom['canonical_id'], custom['canonical_label']) == ('my_custom_w4', 'MyCustom W4')
    assert board['benchmarks'][0]['benchmark_id'] == 'simpler'
    assert custom['paired']['n10_tasks'] == [3]
    assert custom['paired']['gate']['status'] == 'pass'
    assert custom['paired']['gate']['ucb95'] > .05
    assert custom['provenance']['hardware_tier'] == 'edge'

    # Filtering by latency/VRAM works cleanly
    fast = filter_leaderboard(board, max_latency_ms=30.0)
    assert [e['method_id'] for e in fast['entries']] == ['my_custom_w4']

    # Single report lookup works
    rep = build_report('closed_loop_newpolicy_simpler', tmp_path)
    assert rep is not None and rep['kind'] == 'closed_loop' and len(rep['entries']) == 2


def test_real_workspace_results_aggregate():
    results_dir = Path(__file__).resolve().parents[1] / 'results'
    board = build_leaderboard(results_dir)
    assert len(board['entries']) >= 19
    assert 'VLA-Adapter' in board['filters']['models']
    assert 'OpenVLA-7B' in board['filters']['models']
    assert 'LIBERO-Long' in board['filters']['benchmarks']
    assert 'LIBERO-Plus' in board['filters']['benchmarks']
    assert len(board['kernels']) >= 5
    # Round 2 P0 regression gates: only primary n=100/n=40/n=72 remain, sample_videos bind strictly to n=100
    primary = filter_leaderboard(board, model='VLA-Adapter', benchmark='LIBERO-Long')
    assert all(e['report_id'] == 'closed_loop_vla_adapter_long_n100_v1' for e in primary['entries'])
    rep100 = build_report('closed_loop_vla_adapter_long_n100_v1', results_dir)
    assert build_report('closed_loop_vla_adapter_long_v1', results_dir) is None
    assert rep100 and len(rep100['sample_videos']) == 5
    assert all(v['fp16_success'] and not v['quant_success'] for v in rep100['sample_videos'])
    assert len(rep100['episodes_manifest']) == 100
    assert len(rep100['task_breakdown']) == 10
    cmp_fine_iso = compare_report_methods(rep100, 'rtn_isolated_5pct', 'rtn_fine_5pct')
    assert cmp_fine_iso['status'] == 'VALID' and cmp_fine_iso['n'] == 100
    assert cmp_fine_iso['n11'] + cmp_fine_iso['n10'] + cmp_fine_iso['n01'] + cmp_fine_iso['n00'] == 100
    cmp_rev = compare_report_methods(rep100, 'rtn_fine_5pct', 'rtn_isolated_5pct')
    assert cmp_rev['n10'] == cmp_fine_iso['n01'] and cmp_rev['n01'] == cmp_fine_iso['n10']
    rep_plus = build_report('closed_loop_vla_adapter_liberoplus_v1', results_dir)
    assert rep_plus and rep_plus['attached_selector'] is not None
    assert len(rep_plus['episodes_manifest']) == 72
    assert len(rep_plus['task_breakdown']) == 6


def test_completed_platform_run_auto_enters_leaderboard(tmp_path: Path):
    run_dir = tmp_path / 'platform' / 'user_run_001'
    (run_dir / 'report').mkdir(parents=True)
    for method, eps in (('fp16', [True, True, False, True]), ('my_user_w4', [True, False, False, True])):
        sdir = run_dir / 'results' / method / 'vla_adapter' / 'libero_10'
        sdir.mkdir(parents=True)
        (sdir / 'gpu0_task0_results.json').write_text(json.dumps({
            'task_suite': 'libero_10', 'task_id': 0,
            'total_episodes': 4, 'successes': sum(eps),
            'episodes': [
                {'episode_idx': i, 'seed': 42 + i, 'status': 'success' if ok else 'timeout', 'success': ok,
                 'aux': {'initial_state_sha256': f'sha_{i}'}}
                for i, ok in enumerate(eps)
            ],
        }))
    (run_dir / 'report' / 'report.json').write_text(json.dumps({
        'schema': 'embodiq/pipeline-report/1',
        'run_id': 'user_run_001',
        'complete': True,
        'cells': [
            {'model': 'vla_adapter', 'method': 'fp16', 'suite': 'libero_10', 'n_episodes': 4, 'n_success': 3, 'success_rate': 0.75, 'query_ms': 85.0, 'steady_nvml_gib': 3.5},
            {'model': 'vla_adapter', 'method': 'my_user_w4', 'suite': 'libero_10', 'n_episodes': 4, 'n_success': 2, 'success_rate': 0.50, 'query_ms': 110.0, 'steady_nvml_gib': 1.9},
        ],
    }))
    board = build_leaderboard(tmp_path)
    assert len(board['entries']) == 2
    var = next(e for e in board['entries'] if e['method_id'] == 'my_user_w4')
    assert var['paired']['n10'] == 1 and var['paired']['n11'] == 2
    rep = build_report('run_user_run_001', tmp_path)
    assert rep is not None and len(rep['entries']) == 2


def test_benchmark_views_and_perturbations():
    root = Path(__file__).resolve().parents[1] / 'results'
    board = build_leaderboard(root)
    assert not board['errors']
    summary = board['scale_summary']
    assert summary['n_models'] >= 2 and summary['n_benchmarks'] >= 2
    assert summary['n_methods'] >= 8 and summary['total_paired_episodes'] >= 1496
    assert summary['total_paired_episodes'] == sum(e['n'] for e in board['entries'] if e['is_primary'])
    assert {k['model'] for k in board['kernels']} == {'VLA-Adapter', 'OpenVLA-7B'}
    clean, plus = board['benchmarks'][:2]
    assert [clean['benchmark_id'], plus['benchmark_id']] == ['libero_long', 'libero_plus']
    assert clean['total_paired_runs'] >= 920 and plus['total_paired_runs'] >= 576
    assert [m['n'] for m in clean['models'][:2]] == [100, 40] and len(clean['models']) >= 2
    assert plus['is_perturbed'] and plus['subtitle'] == '6 类环境扰动 · 72 局'
    long_matrix, plus_matrix = board['cross_model_matrix'][:2]
    assert len(long_matrix['rows']) == summary['n_methods']
    assert set(long_matrix['rows'][0]['cells']) >= {'VLA-Adapter', 'OpenVLA-7B'}
    assert 'OpenVLA-7B' in plus_matrix['models'] and 'OpenVLA-7B' not in plus_matrix['rows'][0]['cells']
    shift = next(s for s in board['clean_to_perturbed'] if s['model'] == 'VLA-Adapter')
    assert len(shift['rows']) >= 8
    fine = next(r for r in shift['rows'] if r['canonical_id'] == 'rtn_fine_5pct')
    assert (fine['clean_n10'], fine['clean_fp_ok'], fine['perturbed_n10'], fine['perturbed_fp_ok']) == (3, 95, 4, 42)
    assert fine['drop_pp'] == 33.28
    detail = build_report(shift['perturbed_report_id'], root)
    for e in board['entries']:
        assert e['canonical_id'] and e['canonical_label']
        if e['report_id'] == shift['perturbed_report_id']:
            # Summary-only GPU results may arrive before their per-task files.
            if not e.get('perturbation_rates') and e['method_id'] in NEW_METHODS:
                continue
            rates = e['perturbation_rates']
            assert rates == next(d for d in detail['entries'] if d['method_id'] == e['method_id'])['perturbation_rates']
            assert len(rates) == 6 and all(r['n'] == 12 and r['label'] for r in rates.values())
            assert sum(r['success'] for r in rates.values()) == e['success']
            assert sum(r['fp_ok'] for r in rates.values()) == 42
            assert sum(r['n10'] for r in rates.values()) == e['paired']['n10']


def test_alias_alignment_and_primary_only_totals(tmp_path):
    assert build_leaderboard(tmp_path)['scale_summary']['n_models'] == 0
    for name, bench, n, methods in [
        ('old', 'libero', 4, ['fp16', 'old_method']),
        ('long', 'libero', 20, ['fp_fp', 'rtn', 'gptq_512', 'awq', 'smoothquant']),
        ('plus', 'liberoplus', 8, ['fp16', 'rtn_uniform', 'gptq', 'awq_512', 'smoothquant_guarded_512']),
    ]:
        doc = {'model': 'fastwam', 'benchmark': bench, 'groups': {m: {'n': n, 'sr': 0.5} for m in methods}}
        (tmp_path / f'{name}.json').write_text(json.dumps(doc))
    (tmp_path / 'kernel_bench_fastwam_v1.json').write_text(json.dumps({
        'checkpoint': '/checkpoints/folder', 'results': {'fp16': {'p50_ms': 10}},
    }))
    board = build_leaderboard(tmp_path)
    assert board['kernels'][0]['model'] == 'FastWAM'
    assert board['scale_summary']['total_paired_episodes'] == 140
    assert board['scale_summary']['n_methods'] == 5
    shift, = board['clean_to_perturbed']
    assert shift['clean_report_id'] == 'long'
    assert [r['canonical_id'] for r in shift['rows']] == ['fp16', 'smoothquant', 'awq', 'rtn_uniform', 'gptq']
    assert shift['rows'][3]['clean_method_id'] == 'rtn' and shift['rows'][3]['perturbed_method_id'] == 'rtn_uniform'
    assert shift['rows'][3]['clean_n10'] is None


def test_embedded_episodes_pair_against_baseline_by_full_state_and_category(tmp_path):
    rows = [
        {'method': method, 'task_id': 1, 'episode_idx': i, 'init_sha': f'common-prefix-{i}',
         'success': method == 'fp_fp', 'steps': 20, 'category': 'Light Conditions'}
        for method in ('rtn', 'fp_fp') for i in range(3)
    ]
    submission = {
        'schema': 'closed_loop_v1', 'model': 'MyVLA', 'benchmark': 'LIBERO-Plus', 'source': 'local',
        'groups': {'rtn': {'n': 3, 'sr': 0, 'success': 0}, 'fp_fp': {'n': 3, 'sr': 1, 'success': 3}},
        'paired_comparisons': {'rtn': {'n': 3, 'n11': 0, 'n10': 3, 'n01': 0, 'n00': 0}},
        'episode_rows': rows,
    }
    path = tmp_path / 'submission.json'
    path.write_text(json.dumps(submission))
    board = build_leaderboard(tmp_path)
    variant = next(e for e in board['entries'] if not e['is_baseline'])
    assert variant['provenance']['source'] == 'local'
    assert variant['perturbation_rates']['Light Conditions']['n10'] == 3
    report = build_report('submission', tmp_path)
    assert compare_report_methods(report, 'fp_fp', 'rtn')['status'] == 'VALID'

    rows[0]['init_sha'] = 'common-prefix-9'
    rows[1]['category'] = 'Robot Initial States'
    path.write_text(json.dumps(submission))
    report = build_report('submission', tmp_path)
    comparison = compare_report_methods(report, 'fp_fp', 'rtn')
    assert comparison['status'] == 'PARTIAL' and comparison['n10'] == 1
    assert len(comparison['missing_b']) == 2 and not comparison['missing_a']


def test_suite_catalog_preserves_measurement_scopes():
    root = Path(__file__).resolve().parents[1] / 'results'
    catalog = build_leaderboard(root)['suite_catalog']
    summary = catalog['summary']
    assert summary['n_models'] >= 3 and summary['n_benchmarks'] == 10
    assert summary['n_methods'] >= 13 and summary['total_paired_episodes'] >= 25496
    assert summary['total_paired_episodes'] == sum(t['total_paired_episodes'] for t in catalog['tabs'])
    assert catalog['models'][:3] == ['VLA-Adapter', 'FastWAM', 'OpenVLA-7B']
    clean, plus = catalog['tabs'][:2]
    assert '40 任务 × 50 种初态 = 2,000 局' in clean['subtitle']
    assert all(t['open_submission'] == (not t['rows']) for t in catalog['tabs'])
    # Each report has its own 72 initial states, even when two runs have equal sizes.
    plus_reports = {r['detail_report_id'] for r in plus['rows']}
    assert plus['paired_sample_size'] == (72 if len(plus_reports) == 1 else None)
    assert {r['primary_n'] for r in plus['rows']} == {72}
    assert [c['label'] for c in clean['columns']] == ['Spatial', 'Object', 'Goal', 'Long']
    rows = {(r['model'], r['canonical_id']): r for r in clean['rows']}
    assert len(rows) == len(clean['rows']) >= 16
    mixed = rows['VLA-Adapter', 'rtn_mixed']
    assert mixed['primary_label'] == '全 40 任务均值'
    assert '40 任务 × 50 初态 = 2,000 局' in mixed['protocol_note']
    assert (mixed['primary_sr'], mixed['primary_n'], mixed['paired']['n10']) == (0.9715, 2000, 42)
    assert mixed['detail_method_id'] == 'rtn_fine_5pct' and mixed['ablation_pair']['isolated']['n10'] == 5
    assert mixed['detail_report_id'] == 'closed_loop_vla_adapter_long_n100_v1'
    assert rows['FastWAM', 'awq']['detail_report_id'] == 'baseline_fastwam_libero'
    assert rows['OpenVLA-7B', 'rtn_mixed']['detail_report_id'] == 'baseline_openvla_libero'
    assert rows['OpenVLA-7B', 'fp8']['primary_n'] == 40
    assert ('OpenVLA-7B', 'gptq') not in rows
    for mid in ['smoothquant', 'gptq', 'fp8']:
        r = rows['VLA-Adapter', mid]
        assert r['primary_n'] == 100 and list(r['suite_scores']) == ['libero_10']
    adapter = [r for r in plus['rows'] if r['model'] == 'VLA-Adapter']
    assert [r['method_label'] for r in adapter if r['canonical_id'] not in NEW_METHODS] == [
        'FP16', 'SmoothQuant', 'FP8', 'RTN-Mixed', 'AWQ', 'RTN', 'GPTQ',
    ]
    for r in plus['rows']:
        ref = r['suite_scores'].get('Sensor Noise')
        assert bool(ref) == (r['model'] == 'VLA-Adapter' and r['canonical_id'] in ('fp16', 'rtn_mixed', 'awq', 'rtn'))
        if ref:
            assert ref['n_tasks'] == 833 and ref['source'] == 'robustness.json' and 'n10' not in ref
        measured = [s for s in r['suite_scores'].values() if 'n10' in s]
        if r['canonical_id'] in NEW_METHODS and not measured:
            continue
        assert sum(s['n'] for s in measured) == r['paired']['n'] == 72
        assert sum(s['n10'] for s in measured) == r['paired']['n10']


def test_virtual_baselines_pair_full_hash_and_separate_long_manifest():
    root = Path(__file__).resolve().parents[1]
    doc = json.loads((root / 'baselines/libero_quant_v1/baseline.json').read_text())
    keys = ('n11', 'n10', 'n01', 'n00')
    for fam in ('fastwam', 'vla_adapter', 'openvla'):
        rep = build_report(f'baseline_{fam}_libero', root / 'results')
        assert rep['schema_version'] == 'report.v1'
        assert [e['method_id'] for e in rep['entries']] == ['fp16', 'rtn', 'rtn_mixed', 'awq']
        assert len(rep['task_breakdown']) == 4
        assert len(rep['episodes_manifest']) == 500
        assert {ep['suite'] for ep in rep['episodes_manifest']} == {'libero_10'}
        assert [ep['slot_idx'] for ep in rep['episodes_manifest']] == list(range(50)) * 10
        rows = {r['method']: r for r in doc['rows'] if r['model'] == fam}
        for e in rep['entries']:
            mid = e['method_id']
            assert e['n'] == 2000 and e['sr'] == round(rows[mid]['four_suite_mean'], 4)
            assert e['peak_vram_mib'] == 1024 * e['efficiency']['steady_nvml_gib']
            assert e['latency_p95_ms'] == e['efficiency']['query_p95_ms']
            assert e['hardware'] == 'NVIDIA L40 (48 GB)'
            for suite in rep['task_breakdown']:
                def successes(method):
                    records = rows[method]['suites'][suite['row_key']]['episodes']
                    return {(task, i, sha) for task, i, ok, _, sha in records if ok}
                a, b = successes('fp16'), successes(mid)
                s = suite['methods'][mid]
                assert [s[k] for k in keys] == [len(a & b), len(a - b), len(b - a), 500 - len(a | b)]
                assert s['sr'] == len(b) / 500 and s['delta_sr'] == (len(b) - len(a)) / 500
            p = e['paired']
            assert all(p[k] == sum(s['methods'][mid][k] for s in rep['task_breakdown']) for k in keys)
            assert set(p['gates_by_limit']) == {'0.02', '0.05', '0.10'}
            if mid != 'fp16':
                assert p['gate'] == risk_gate(p['n10'], p['n11'] + p['n10'])
                cmp = compare_report_methods(rep, 'fp16', mid)
                assert cmp['status'] == 'VALID' and cmp['n'] == 500
                assert all(cmp[k] == e['suite_scores']['libero_10'][k] for k in keys)


def test_catalog_imports_custom_suites_without_baselines(tmp_path):
    assert build_report('baseline_fastwam_libero', tmp_path) is None
    for suite in ('simpler_google_robot', 'calvin_abc_d', 'libero_spatial', 'libero_goal', 'libero_10', 'libero_object'):
        doc = {'schema': 'closed_loop_v1', 'model': 'MyPolicy', 'task_suite': suite,
               'groups': {'fp16': {'n': 4, 'sr': .75}, 'my_w4': {'n': 4, 'sr': .5}},
               'paired_comparisons': {'my_w4': {'n11': 2, 'n10': 1, 'n01': 0, 'n00': 1}}}
        (tmp_path / f'closed_loop_{suite}.json').write_text(json.dumps(doc))
    catalog = build_leaderboard(tmp_path)['suite_catalog']
    assert catalog['models'] == ['MyPolicy']
    clean, plus, _, _, simpler, calvin, *_ = catalog['tabs']
    for tab in (clean, simpler, calvin):
        assert [r['canonical_id'] for r in tab['rows']] == ['fp16', 'my_w4']
        assert not tab['open_submission']
    assert clean['rows'][1]['primary_n'] == 16 and clean['rows'][1]['paired']['n10'] == 4
    assert not plus['rows']


def test_selector_ablation_matches_direct_comparison():
    root = Path(__file__).resolve().parents[1] / 'results'
    for name, n in [('long_n100', 100), ('liberoplus', 72)]:
        rep = build_report(f'closed_loop_vla_adapter_{name}_v1', root)
        pair = rep['selector_ablation']
        assert pair['comparison']['n'] == n
        assert pair['comparison'] == compare_report_methods(rep, 'rtn_isolated_5pct', 'rtn_fine_5pct')
        assert pair['fine']['n10'] < pair['isolated']['n10']


def test_baseline_pairing_ignores_order_and_rejects_wrong_initial_state(tmp_path):
    root = Path(__file__).resolve().parents[1]
    rel = Path('baselines/libero_quant_v1/baseline.json')
    doc = json.loads((root / rel).read_text())
    doc['rows'] = [r for r in doc['rows'] if r['model'] == 'fastwam']
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    records = next(r for r in doc['rows'] if r['method'] == 'rtn')['suites']['libero_10']['episodes']
    records.reverse()
    path.write_text(json.dumps(doc))
    report = build_report('baseline_fastwam_libero', tmp_path / 'results')
    paired = report['entries'][1]['paired']
    assert [paired[k] for k in ('n11', 'n10', 'n01', 'n00')] == [1902, 33, 35, 30]
    assert paired['delta_sr'] == .001 and paired['gate']['status'] == 'pass'

    records[0][-1] = records[0][-1][:-2] + 'xx'
    path.write_text(json.dumps(doc))
    changed = build_report('baseline_fastwam_libero', tmp_path / 'results')
    paired = changed['entries'][1]['paired']
    assert paired['n'] == 1999 and paired['gate']['status'] == 'invalid'
    cmp = compare_report_methods(changed, 'fp16', 'rtn')
    assert cmp['status'] == 'PARTIAL' and cmp['n'] == 499 and cmp['missing_b'] == ['libero_10:t9:e49']


def test_partial_upload_links_to_its_own_long_score_and_preserves_metadata(tmp_path):
    for name, n in [('libero_spatial', 50), ('libero_10', 10)]:
        doc = {
            'schema': 'closed_loop_v1', 'model': 'New Arm', 'benchmark': 'libero', 'task_suite': name,
            'groups': {
                'fp16': {'n': n, 'success': n, 'sr': 1},
                'custom': {'n': n, 'success': n-1, 'sr': (n-1)/n, 'precision': 'W4A8', 'weight_bits': 4,
                           'calibration_kind': 'calibrated', 'query_p95_ms': 21.3},
            },
            'paired_comparisons': {'custom': {'n11': n-1, 'n10': 1, 'n01': 0, 'n00': 0}},
        }
        (tmp_path / f'closed_loop_{name}.json').write_text(json.dumps(doc))
    catalog = build_leaderboard(tmp_path)['suite_catalog']
    row = catalog['tabs'][0]['rows'][1]
    assert (row['primary_n'], row['primary_sr'], row['primary_label']) == (10, .9, 'LIBERO-Long (10 任务)')
    assert row['suite_scores']['libero_spatial']['sr'] == .98 and row['detail_report_id'] == 'closed_loop_libero_10'
    assert row['precision'] == 'W4A8' and row['weight_bits'] == 4 and row['calibration_kind'] == 'calibrated'
    assert row['latency_p95_ms'] == 21.3


def test_ten_benchmark_tabs_and_submission_dimensions(tmp_path):
    from embodiq.benchmarks.registry import get_benchmark

    expected = [
        ('libero', 'LIBERO', 'populated', '', ['Spatial', 'Object', 'Goal', 'Long']),
        ('libero_plus', 'LIBERO-Plus', 'populated', '',
         ['相机视角', '初态偏移', '语言改写', '光照变化', '背景纹理', '物体布局', '传感器噪声']),
        ('robodojo', 'RoboDojo', 'unified_2026', 'robodojo_sim42 / robodojo_realeval18',
         ['Generalization (泛化)', 'Memory (记忆)', 'Precision (精度)', 'Long-Horizon (长程)', 'Open-Vocab (开放词汇)']),
        ('robolab120', 'RoboLab-120', 'unified_2026', 'robolab_120', ['Pick & Place', 'Articulated', 'Multi-Step']),
        ('simpler', 'SIMPLER', 'sim2real', 'simpler_widowx / simpler_google_robot', ['WidowX', 'Google Robot']),
        ('calvin', 'CALVIN', 'sim2real', 'calvin_abc_d', ['1-Task', '2-Task', '3-Task', '4-Task', '5-Task']),
        ('robotwin2', 'RoboTwin 2.0', 'specialized', 'robotwin2_easy / robotwin2_hard', ['Easy', 'Hard']),
        ('robocasa', 'RoboCasa', 'specialized', 'robocasa_single / robocasa_composite', ['Single-Stage', 'Composite']),
        ('maniskill3', 'ManiSkill3', 'specialized', 'maniskill3_rigid / maniskill3_articulated',
         ['Rigid', 'Articulated', 'Dexterous']),
        ('rlbench', 'RLBench', 'specialized', 'rlbench_18 / rlbench_100', ['Pick & Place', 'Articulated', 'Tool Use']),
    ]
    catalog = build_leaderboard(tmp_path)['suite_catalog']
    assert catalog['summary'] == {'n_models': 0, 'n_benchmarks': 10, 'n_methods': 13, 'total_paired_episodes': 0}
    assert [(t['id'], t['label'], t['group'], t['template_hint'], [c['label'] for c in t['columns']])
            for t in catalog['tabs']] == expected
    for tab in catalog['tabs']:
        assert tab['open_submission'] and tab['rows'] == [] and tab['subtitle']
        assert len({c['key'] for c in tab['columns']}) == len(tab['columns'])
        assert get_benchmark(tab['id']).name == ('liberoplus' if tab['id'] == 'libero_plus' else tab['id'])
        if tab['template_hint']:
            for suite in tab['template_hint'].split(' / '):
                assert _clean_benchmark(None, suite) == (tab['label'], suite)
                assert _clean_benchmark(tab['label'], suite) == (tab['label'], suite)
    assert _clean_benchmark('libero_plus', 'libero_10') == ('LIBERO-Plus', 'libero_10')
    assert _clean_benchmark('libero', 'libero_goal') == ('LIBERO-Goal', 'libero_goal')
    for name, label in [('robolab', 'RoboLab-120'), ('robotwin', 'RoboTwin 2.0'), ('maniskill', 'ManiSkill3')]:
        assert _clean_benchmark(name, 'subset') == (label, 'subset')


def test_thirteen_standard_protocols_and_categories(tmp_path):
    expected = {
        'fp16': ('FP16', 'baseline', 'FP16 / BF16'), 'smoothquant': ('SmoothQuant', 'llm_ptq', 'W8A8'),
        'fp8': ('FP8', 'llm_ptq', 'FP8 E4M3'), 'rtn_mixed': ('RTN-Mixed', 'vla_native', 'W4 + 关键层 BF16'),
        'quantvla': ('QuantVLA', 'vla_native', "W4 · CVPR'26"), 'qvla': ('QVLA', 'vla_native', "W8/4/3 · ICLR'26"),
        'eaqvla': ('EaqVLA', 'vla_native', 'W4 · EaqVLA'), 'quarot': ('QuaRot', 'llm_ptq', 'W4A8 Hadamard'),
        'awq': ('AWQ', 'llm_ptq', 'W4G128'), 'nf4': ('NF4', 'industrial', 'NF4 G64'),
        'hqq': ('HQQ', 'industrial', 'W4G128 (Lp=0.7)'), 'rtn': ('RTN', 'llm_ptq', 'W4G128'),
        'gptq': ('GPTQ', 'llm_ptq', 'W4G128'),
    }
    calibrated = {'smoothquant', 'gptq', 'awq', 'quantvla', 'qvla', 'eaqvla'}
    keys = {'label', 'short_label', 'family', 'category', 'method_category', 'precision', 'weight_bits',
            'calibration_kind', 'budget_bf16', 'kernel_id', 'kernel_exact', 'is_baseline', 'protocol_note'}
    for meta in METHOD_REGISTRY.values():
        assert keys <= meta.keys()
        assert meta['category'] == meta['method_category'] in {'baseline', 'vla_native', 'llm_ptq', 'industrial', 'custom'}
    doc = {'model': 'Policy', 'benchmark': 'LIBERO', 'task_suite': 'libero_10',
           'groups': {m: {'n': 4, 'sr': .75} for m in expected},
           'paired_comparisons': {m: {'n11': 2, 'n10': 1, 'n01': 1, 'n00': 0} for m in expected if m != 'fp16'}}
    (tmp_path / 'closed_loop_all.json').write_text(json.dumps(doc))
    board = build_leaderboard(tmp_path)
    catalog = board['suite_catalog']
    assert catalog['summary'] == {'n_models': 1, 'n_benchmarks': 10, 'n_methods': 13, 'total_paired_episodes': 52}
    assert [m['id'] for m in catalog['methods']] == list(expected)
    assert [r['canonical_id'] for r in catalog['tabs'][0]['rows']] == list(expected)
    assert len(board['entries']) == 13
    assert {e['canonical_id'] for e in board['entries']} == set(expected)
    for item in catalog['methods']:
        mid = item['id']
        assert (item['label'], item['method_category'], item['precision']) == expected[mid]
        assert item['calibration_kind'] == ('calibrated' if mid in calibrated else 'none')
        assert item['is_baseline'] == (mid == 'fp16')
        assert item['protocol_note'] and item['short_label'] == item['label']
    for row in board['entries'] + catalog['tabs'][0]['rows'] + build_report('closed_loop_all', tmp_path)['entries']:
        assert (row['method_label'], row['method_category'], row['precision']) == expected[row['method_id']]
    assert {e['method_id'] for e in filter_leaderboard(board, method_category='vla_native')['entries']} == {
        'quantvla', 'qvla', 'eaqvla', 'rtn_mixed'}


def test_external_submissions_fill_dimensions_without_inventing_unmeasured_scores(tmp_path):
    tabs = build_leaderboard(tmp_path)['suite_catalog']['tabs'][2:]
    for tab in tabs:
        key = tab['columns'][0]['key']
        suite = tab['template_hint'].split(' / ')[0]
        doc = {'model': 'Arm', 'task_suite': suite,
               'groups': {'fp16': {'n': 4, 'sr': .75},
                          'nf4': {'n': 4, 'sr': .5, 'suite_scores': {key: {'sr': .5}, 'irrelevant': .2}}},
               'paired_comparisons': {'nf4': {'n11': 2, 'n10': 1, 'n01': 0, 'n00': 1}}}
        (tmp_path / f"closed_loop_{tab['id']}.json").write_text(json.dumps(doc))
    board = build_leaderboard(tmp_path)
    assert len(board['entries']) == 16
    assert board['suite_catalog']['summary']['total_paired_episodes'] == 64
    for tab in board['suite_catalog']['tabs'][2:]:
        assert not tab['open_submission'] and tab['paired_sample_size'] == 4
        fp, quant = tab['rows']
        assert fp['is_baseline'] and quant['method_category'] == 'industrial'
        assert set(quant['suite_scores']) == {tab['columns'][0]['key']}
        assert quant['suite_scores'][tab['columns'][0]['key']]['sr'] == .5
        assert quant['paired']['n10'] == 1


def test_platform_and_external_suite_reports_keep_their_benchmarks(tmp_path):
    root = tmp_path / 'platform' / 'arm' / 'report'
    root.mkdir(parents=True)
    cells = [{'model': 'Arm', 'method': 'fp16', 'suite': suite, 'n_episodes': 4, 'n_success': n}
             for suite, n in [('robotwin2_hard', 1), ('robotwin2_easy', 3)]]
    cells.append({'model': 'Arm', 'method': 'fp16', 'suite': 'sim42', 'benchmark': 'RoboDojo',
                  'n_episodes': 4, 'success_rate': .5, 'by_category': {'Open-Vocab': .25, 'memory': 0}})
    (root / 'report.json').write_text(json.dumps({
        'schema': 'embodiq/pipeline-report/1', 'complete': True, 'run_id': 'arm', 'cells': cells,
    }))
    (tmp_path / 'closed_loop_arm_rlbench_18.json').write_text(json.dumps({
        'model': 'Arm', 'groups': {'fp16': {'n': 4, 'sr': 1}, 'qvla': {'n': 4, 'sr': .5}},
    }))
    board = build_leaderboard(tmp_path)
    tabs = {t['id']: t for t in board['suite_catalog']['tabs']}
    assert {key for key, tab in tabs.items() if tab['rows']} == {'robotwin2', 'robodojo', 'rlbench'}
    row, = tabs['robotwin2']['rows']
    assert {k: v['sr'] for k, v in row['suite_scores'].items()} == {'robotwin2_hard': .25, 'robotwin2_easy': .75}
    dojo, = tabs['robodojo']['rows']
    assert dojo['success'] == 2 and dojo['suite_scores'] == {'memory': {'sr': 0}, 'open_vocab': {'sr': .25}}
    assert build_report(dojo['detail_report_id'], tmp_path)['entries'][0]['benchmark'] == 'RoboDojo'
    assert tabs['rlbench']['rows'][1]['suite_scores'] == {} and tabs['rlbench']['rows'][1]['paired'] is None
    assert board['suite_catalog']['summary']['total_paired_episodes'] == 16


def test_distinct_task_populations_never_overwrite_each_other(tmp_path):
    for suite, n in [('robodojo_sim42', 42), ('robodojo_realeval18', 18), ('rlbench_18', 18), ('rlbench_100', 100)]:
        doc = {'model': 'Arm', 'task_suite': suite,
               'groups': {'fp16': {'n': n, 'sr': .5, 'suite_scores': {'precision': .25, 'tool_use': .75}}}}
        (tmp_path / f'closed_loop_{suite}.json').write_text(json.dumps(doc))
    board = build_leaderboard(tmp_path)
    assert len(board['entries']) == 4 and all(e['is_primary'] for e in board['entries'])
    tabs = {t['id']: t for t in board['suite_catalog']['tabs']}
    assert tabs['robodojo']['task_sets'] == ['robodojo_sim42', 'robodojo_realeval18']
    assert tabs['rlbench']['task_sets'] == ['rlbench_18', 'rlbench_100']
    for key, col, n in [('rlbench', 'tool_use', 118), ('robodojo', 'precision', 60)]:
        tab = tabs[key]
        assert tab['total_paired_episodes'] == n and tab['paired_sample_size'] is None
        assert len(tab['rows']) == len({r['row_id'] for r in tab['rows']}) == 2
        assert all(set(row['suite_scores']) == {col} for row in tab['rows'])


def test_all_ten_benchmarks_with_thirteen_methods_each(tmp_path):
    """Exercise the whole matrix with synthetic files, never the published snapshot."""
    empty = build_leaderboard(tmp_path)['suite_catalog']
    methods = [m['id'] for m in empty['methods']]
    for tab in empty['tabs']:
        tid = tab['id']
        suite = tab['template_hint'].split(' / ')[0] or 'libero_10'
        doc = {
            'schema': 'closed_loop_v1', 'benchmark': tab['label'], 'task_suite': suite, 'model': 'Arm',
            'groups': {mid: {'n': 10, 'success': 8, 'sr': .8} for mid in methods},
            'paired_comparisons': {mid: {'n11': 7, 'n10': 1, 'n01': 1, 'n00': 1} for mid in methods[1:]},
        }
        (tmp_path / f'closed_loop_{tid}.json').write_text(json.dumps(doc))
    board = build_leaderboard(tmp_path)
    assert len(board['entries']) == 130 and len(board['reports']) == 10
    assert board['errors'] == []
    catalog = board['suite_catalog']
    assert catalog['summary'] == {'n_models': 1, 'n_benchmarks': 10, 'n_methods': 13, 'total_paired_episodes': 1300}
    for tab in catalog['tabs']:
        assert tab['open_submission'] is False and tab['total_paired_episodes'] == 130
        assert [r['canonical_id'] for r in tab['rows']] == methods
        assert [r['method_category'] for r in tab['rows']] == [m['method_category'] for m in empty['methods']]
        assert len({r['row_id'] for r in tab['rows']}) == 13
        assert all(r['detail_report_id'] == 'closed_loop_' + tab['id'] for r in tab['rows'])


def test_external_task_files_and_empty_reports(tmp_path):
    rid = 'closed_loop_arm_robodojo_realeval18_v1'
    doc = {'model': 'Arm', 'groups': {'fp16': {'n': 2, 'sr': .5}, 'nf4': {'n': 2, 'sr': 0}},
           'paired_comparisons': {'nf4': {'n11': 0, 'n10': 1, 'n01': 0, 'n00': 1}}}
    (tmp_path / f'{rid}.json').write_text(json.dumps(doc))
    for mid in doc['groups']:
        folder = tmp_path / rid / mid / 'robodojo_realeval18'
        folder.mkdir(parents=True)
        task = {'task_id': 0, 'category': 'Memory', 'task_suite': 'robodojo_realeval18',
                'episodes': [{'episode_idx': i, 'success': mid == 'fp16' and i == 0,
                              'aux': {'initial_state_sha256': str(i)}} for i in range(2)]}
        (folder / 'gpu0_task0_results.json').write_text(json.dumps(task))
    (tmp_path / 'closed_loop_calvin.json').write_text(json.dumps({
        'model': 'Arm', 'task_suite': 'calvin_abc_d', 'groups': {'fp16': {'n': 0, 'sr': None}}}))
    (tmp_path / 'closed_loop_rlbench.json').write_text(json.dumps({**doc, 'complete': False}))
    board = build_leaderboard(tmp_path)
    tab, = [t for t in board['suite_catalog']['tabs'] if not t['open_submission']]
    assert tab['id'] == 'robodojo' and tab['task_sets'] == ['robodojo_realeval18']
    fp, nf4 = tab['rows']
    assert fp['suite_scores']['memory']['sr'] == .5
    assert nf4['suite_scores']['memory']['sr'] == 0
    assert nf4['suite_scores']['memory']['n10'] == 1
    assert len(board['entries']) == 2
