"""embodiq.rating v0: stars per dimension, the gates and caps, and the rating of the frozen v1 baseline."""
import json

from embodiq import pipeline as p
from embodiq import rating as rt

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def row(method, rates, base=None, flips=0):
    """A baseline row; ``flips`` episodes per suite that FP16 solved and this row lost."""
    suites = {}
    for s, r in zip(SUITES, rates):
        n_ok = round(500 * r)
        eps = [[t, e, (t * 50 + e) < n_ok, 100, 'x'] for t in range(10) for e in range(50)]
        suites[s] = {'n_episodes': 500, 'n_success': n_ok, 'success_rate': n_ok / 500, 'episodes': eps}
    return {'model': 'm', 'method': method, 'variant': '', 'suites': suites,
            'four_suite_mean': sum(c['success_rate'] for c in suites.values()) / 4}


def test_star_thresholds():
    assert [rt.stars_higher_better(x, rt.RELIABILITY_PCT) for x in (99, 95, 94.9, 80, 70, 10)] == [5, 5, 4, 3, 2, 1]
    assert [rt.stars_lower_better(x, rt.LATENCY_MS) for x in (5, 10, 15, 60, 300)] == [5, 5, 4, 2, 1]


def test_reliability_caps_an_entry_that_is_not_noninferior():
    base = row('fp16', [.98] * 4)
    worse = row('rtn', [.94] * 4)          # every lost episode is one FP16 solved: Δ = -4 pts
    r = rt.reliability(worse, base)
    assert r['vs_fp16']['delta_pts'] < -3.9 and not r['vs_fp16']['noninferior']
    assert r['stars'] == rt.NONINFERIORITY_CAP and r['capped']
    same = rt.reliability(row('awq', [.98] * 4), base)
    assert same['vs_fp16']['noninferior'] and same['stars'] == 5 and same['vs_fp16']['ci95_pts'] == [0, 0]
    assert rt.reliability(base, base).get('vs_fp16') is None


def test_robustness_penalty_needs_a_material_and_significant_loss():
    entry = {'srs': 0.62, 'retention': {'a': .5, 'b': .74}}
    assert rt.robustness(entry)['stars'] == 3 and rt.robustness(entry)['weakest'] == 'a'
    assert rt.robustness({**entry, 'delta_srs': -.03, 'delta_srs_ci95': [-.05, -.01]})['stars'] == 3
    hit = rt.robustness({**entry, 'delta_srs': -.06, 'delta_srs_ci95': [-.08, -.03]})
    assert hit['stars'] == 2 and 'penalty' in hit
    assert rt.robustness(None)['stars'] is None


def test_efficiency_combines_latency_and_memory():
    e = rt.efficiency({'per_action_ms': 6.4, 'steady_nvml_gib': 9.3, 'energy_per_action_mj': 1200})
    assert (e['latency_stars'], e['memory_stars'], e['stars']) == (5, 3, 4) and e['energy_per_action_j'] == 1.2
    assert rt.efficiency(None)['stars'] is None


def test_overall_is_capped_by_the_weakest_dimension_and_gated():
    dims = {'reliability': {'stars': 5, 'vs_fp16': {'noninferior': True}}, 'robustness': {'stars': 1},
            'efficiency': {'stars': 5}}
    o = rt.overall(dims, compressed=True)
    assert o['score'] == 0.5 * 5 + 0.3 * 1 + 0.2 * 5 and o['stars'] == 2 and o['deployable']
    dims['reliability'] = {'stars': 3, 'vs_fp16': {'noninferior': False}}
    assert rt.overall(dims, compressed=True)['gate_failures'] == ['not non-inferior to FP16']
    partial = rt.overall({'reliability': {'stars': 5}, 'robustness': {'stars': None}, 'efficiency': {'stars': 3}},
                         compressed=False)
    assert partial['provisional'] and partial['missing'] == ['robustness'] and partial['stars'] == 4


def test_frozen_v1_rating_is_reproducible():
    baseline = json.loads((p.ROOT / 'baselines/libero_quant_v1/baseline.json').read_text())
    rob = json.loads((p.ROOT / 'baselines/liberoplus_subset_v1/vla_adapter/robustness.json').read_text())
    doc = rt.rate(baseline, {'vla_adapter': rob})
    committed = json.loads((p.ROOT / 'baselines/libero_quant_v1/rating_v0/rating.json').read_text())
    assert json.loads(json.dumps(doc)) == committed
    by = {(e['model'], e['method']): e for e in doc['entries']}
    assert by[('vla_adapter', 'rtn')]['overall']['deployable'] is False
    assert by[('vla_adapter', 'awq')]['overall']['deployable'] is True
    assert all(e['overall']['provisional'] for e in doc['entries'] if e['model'] != 'vla_adapter')
