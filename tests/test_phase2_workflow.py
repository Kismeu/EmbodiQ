"""Tests for Phase 2: quant_doctor 4-check health suite & keep_bf16 recipe loop."""
from __future__ import annotations

import json
from pathlib import Path

from embodiq.core.quant_doctor import run_quant_doctor


def test_quant_doctor_reports_four_checks_with_fp16_ref(tmp_path: Path):
    (tmp_path / 'closed_loop_vla_adapter_long_v1.json').write_text(json.dumps({
        'groups': {
            'fp16': {'sr': 0.975},
            'smoothquant': {'sr': 0.10},
            'smoothquant_guarded_512': {'sr': 1.00},
        }
    }))
    (tmp_path / 'closed_loop_vla_adapter_liberoplus_v1.json').write_text(json.dumps({
        'groups': {'fp16': {'sr': 0.6389}, 'gptq': {'sr': 0.3611}, 'gptq_512': {'sr': 0.5833}}
    }))
    (tmp_path / 'pi05_cross_module_v1.json').write_text(json.dumps({
        'methods': {'rtn': {'fake_vs_real_rel_l2': 0.002}}
    }))
    (tmp_path / 'vla_adapter_long_selector_v1.json').write_text(json.dumps({
        'rollout_drift': {'layers': [{'layer': 'layers.10.mlp.down_proj', 'fp_overflow_ratio': 1.7405, 'q_overflow_ratio': 1.5676}]}
    }))

    out = run_quant_doctor(tmp_path)
    assert out['schema_version'] == 'doctor.v1'
    assert len(out['checks']) == 4
    by_id = {c['id']: c for c in out['checks']}
    assert by_id['dead_channel_scale']['status'] == 'PASS'
    assert by_id['calibration_rank']['status'] == 'WARN'
    assert by_id['fake_vs_real_fidelity']['status'] == 'PASS'
    assert '1.740' in by_id['rollout_activation_drift']['fp16_ref']
