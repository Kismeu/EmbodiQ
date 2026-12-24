"""Tests for Phase 2 & Round 2: report-scoped quant_doctor with real paired drift & conformance fields."""
from __future__ import annotations

import json
from pathlib import Path

from embodiq.core.quant_doctor import run_quant_doctor


def test_quant_doctor_reports_four_checks_with_paired_fp16_drift(tmp_path: Path):
    (tmp_path / 'closed_loop_vla_adapter_long_v1.json').write_text(json.dumps({
        'groups': {
            'fp16': {'sr': 0.975},
            'smoothquant': {'sr': 0.10},
            'smoothquant_fine_5pct': {'sr': 0.05},
            'smoothquant_guarded_512': {'sr': 1.00},
            'gptq': {'sr': 0.3611},
            'gptq_512': {'sr': 0.5833},
        },
        'paired_comparisons': {
            'gptq_512': {'n': 36, 'n11': 21, 'n10': 2, 'n01': 0, 'n00': 13},
        },
    }))
    (tmp_path / 'vla_adapter_long_selector_v1.json').write_text(json.dumps({
        'fp_drift': {'fp_rollout_12steps': {'layers.10.mlp.down_proj': {'max_ratio': 1.7405}}},
        'methods': {
            'rtn': {
                'conformance': {'real_vs_fake': {'rel_l2': 0.002}},
                'drift': {'rtn_rollout_12steps': {'layers.10.mlp.down_proj': {'max_ratio': 1.5676}}},
            }
        },
    }))

    out = run_quant_doctor(tmp_path, report_id='closed_loop_vla_adapter_long_v1')
    assert out['schema_version'] == 'doctor.v1'
    assert out['scope'] == 'closed_loop_vla_adapter_long_v1'
    assert len(out['checks']) == 4
    by_id = {c['id']: c for c in out['checks']}
    assert '10.0%' in by_id['dead_channel_scale']['evidence']  # uses raw smoothquant, not 5% mixed
    assert '63.9%' in by_id['calibration_rank']['fp16_ref']    # uses paired subset 23/36
    assert by_id['fake_vs_real_fidelity']['status'] == 'PASS'
    assert '1.568' in by_id['rollout_activation_drift']['evidence']
    assert '1.740' in by_id['rollout_activation_drift']['fp16_ref']
