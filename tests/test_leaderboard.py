"""Tests for Python single-source leaderboard and report aggregation."""
from __future__ import annotations

import json
from pathlib import Path

from embodiq.core.leaderboard import (
    build_leaderboard,
    build_report,
    clopper_pearson_ucb95,
    compare_report_methods,
    filter_leaderboard,
    risk_gate,
    wilson_ci95,
)


def test_exact_binomial_and_wilson_math():
    lo, hi = wilson_ci95(23, 36)
    assert 0.47 < lo < 0.49 and 0.77 < hi < 0.79
    # 0 regressions out of 59 FP successes => UCB <= 0.05 (PASS)
    assert clopper_pearson_ucb95(0, 59) <= 0.05
    assert risk_gate(0, 59)['status'] == 'pass'
    # 0 regressions out of 23 FP successes => UCB > 0.05 (insufficient)
    assert clopper_pearson_ucb95(0, 23) > 0.05
    assert risk_gate(0, 23)['status'] == 'insufficient'
    # 3 regressions out of 23 FP successes => CRR > 0.05 (fail)
    g = risk_gate(3, 23)
    assert g['status'] == 'fail' and abs(g['crr'] - 3 / 23) < 1e-3
    assert risk_gate(0, 100, valid=False)['status'] == 'invalid'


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
    assert (custom['canonical_id'], custom['canonical_label']) == ('my_custom_w4', 'MyCustom W4')
    assert board['benchmarks'][0]['benchmark_id'] == 'simpler'
    assert custom['paired']['n10_tasks'] == [3]
    assert custom['paired']['gate']['status'] == 'insufficient'  # 1/80 UCB ~0.058 > 0.05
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
    assert len(board['entries']) == 19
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
    assert board['scale_summary'] == {
        'n_models': 2, 'n_benchmarks': 2, 'n_methods': 8, 'total_paired_episodes': 1496,
    }
    assert {k['model'] for k in board['kernels']} == {'VLA-Adapter', 'OpenVLA-7B'}
    clean, plus = board['benchmarks']
    assert [clean['benchmark_id'], plus['benchmark_id']] == ['libero_long', 'libero_plus']
    assert [clean['total_paired_runs'], plus['total_paired_runs']] == [920, 576]
    assert [m['n'] for m in clean['models']] == [100, 40]
    assert plus['is_perturbed'] and plus['subtitle'] == '6 类环境扰动 · 72 局'
    long_matrix, plus_matrix = board['cross_model_matrix']
    assert len(long_matrix['rows']) == 8
    assert set(long_matrix['rows'][0]['cells']) == {'VLA-Adapter', 'OpenVLA-7B'}
    assert 'OpenVLA-7B' in plus_matrix['models'] and 'OpenVLA-7B' not in plus_matrix['rows'][0]['cells']
    shift, = board['clean_to_perturbed']
    assert shift['model'] == 'VLA-Adapter' and len(shift['rows']) == 8
    fine = next(r for r in shift['rows'] if r['canonical_id'] == 'rtn_fine_5pct')
    assert (fine['clean_n10'], fine['clean_fp_ok'], fine['perturbed_n10'], fine['perturbed_fp_ok']) == (3, 95, 4, 42)
    assert fine['drop_pp'] == 33.28
    detail = build_report(shift['perturbed_report_id'], root)
    for e in board['entries']:
        assert e['canonical_id'] and e['canonical_label']
        if e['benchmark'] == 'LIBERO-Plus':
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
