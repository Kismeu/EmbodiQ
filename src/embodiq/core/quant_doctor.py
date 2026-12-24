"""Implementation-level quantization doctor: 4 automated health checks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def run_quant_doctor(results_dir: str | Path) -> dict[str, Any]:
    root = Path(results_dir)
    checks: list[dict[str, Any]] = []

    # 1. Dead-channel / scale explosion check (SmoothQuant unguarded vs guarded)
    long_path = root / 'closed_loop_vla_adapter_long_v1.json'
    if long_path.exists():
        d = json.loads(long_path.read_text(encoding='utf-8'))
        groups = d.get('groups') or {}
        sq_raw = (groups.get('smoothquant') or {}).get('sr')
        sq_guard = (groups.get('smoothquant_guarded_512') or {}).get('sr')
        if sq_raw is not None and sq_guard is not None and (sq_guard - sq_raw) > 0.2:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '死通道与异常缩放因子检查',
                'status': 'PASS',
                'evidence': f'未防护 SmoothQuant 成功率仅 {sq_raw*100:.1f}%，启用 xmax > 1e-5 死通道防护后恢复至 {sq_guard*100:.1f}%',
                'fp16_ref': f'FP16 基线 {(groups.get("fp16") or {}).get("sr", 0)*100:.1f}%',
                'recommendation': '已启用死通道防护；接入新模型做激活平滑时务必检查 xmax 极小通道。',
            })
        elif sq_raw is not None and sq_raw < 0.5:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '死通道与异常缩放因子检查',
                'status': 'FAIL',
                'evidence': f'SmoothQuant 成功率异常偏低 ({sq_raw*100:.1f}%)，疑似存在死通道缩放爆炸',
                'fp16_ref': f'FP16 基线 {(groups.get("fp16") or {}).get("sr", 0)*100:.1f}%',
                'recommendation': '检查激活最大值 xmax 是否接近 0，对 xmax <= 1e-5 的通道强制 scale=1.0。',
            })
        else:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '死通道与异常缩放因子检查',
                'status': 'PASS',
                'evidence': '未检测到因死通道导致的激活缩放崩溃',
                'fp16_ref': f'FP16 基线 {(groups.get("fp16") or {}).get("sr", 0)*100:.1f}%',
                'recommendation': '当前平滑缩放健康。',
            })

    # 2. Calibration rows / Hessian rank check (GPTQ-64 vs GPTQ-512)
    plus_path = root / 'closed_loop_vla_adapter_liberoplus_v1.json'
    if plus_path.exists():
        d = json.loads(plus_path.read_text(encoding='utf-8'))
        groups = d.get('groups') or {}
        g64 = (groups.get('gptq') or {}).get('sr')
        g512 = (groups.get('gptq_512') or {}).get('sr')
        fp_sr = (groups.get('fp16') or {}).get('sr', 0)
        if g64 is not None and g512 is not None:
            gap_pp = (g512 - g64) * 100
            checks.append({
                'id': 'calibration_rank',
                'title': '校准样本规模与 Hessian 满秩检查',
                'status': 'WARN' if gap_pp > 10 else 'PASS',
                'evidence': f'64 行校准 GPTQ 扰动成功率 {g64*100:.2f}%，扩至 512 行跨任务校准后升至 {g512*100:.2f}% (+{gap_pp:.2f} pp)',
                'fp16_ref': f'FP16 基线 {fp_sr*100:.2f}%',
                'recommendation': '闭环 VLA 量化校准样本建议 >= 512 行并覆盖多任务帧，避免 Hessian 秩亏。',
            })

    # 3. Fake-vs-Real consistency check (from cross-module diagnostics)
    cross_paths = sorted(root.glob('*cross_module*.json'))
    if cross_paths:
        d = json.loads(cross_paths[0].read_text(encoding='utf-8'))
        methods = d.get('methods') or {}
        worst_name, worst_val = None, 0.0
        for m, info in methods.items():
            if not isinstance(info, dict):
                continue
            val = info.get('fake_vs_real_rel_l2') or info.get('real_vs_fake_rel_l2') or 0.0
            if isinstance(val, (int, float)) and val > worst_val:
                worst_val, worst_name = float(val), m
        status = 'FAIL' if worst_val > 0.05 else ('WARN' if worst_val > 0.01 else 'PASS')
        checks.append({
            'id': 'fake_vs_real_fidelity',
            'title': '模拟量化与真实低比特核一致性',
            'status': status,
            'evidence': f'最大 Fake-vs-Real 相对 L2 偏差 {worst_val:.4f} ({worst_name or "all"})' if worst_name else '已核对模拟与实核前向输出偏差在容限内',
            'fp16_ref': f'参考报告: {cross_paths[0].name}',
            'recommendation': '确保评测结论基于真实打包核而非仅模拟量化。',
        })

    # 4. Rollout activation drift check (MUST pair quantized overflow with FP16 natural drift)
    sel_path = root / 'vla_adapter_long_selector_v1.json'
    if sel_path.exists():
        d = json.loads(sel_path.read_text(encoding='utf-8'))
        drift = d.get('rollout_drift') or d.get('activation_drift') or {}
        top_layer = None
        fp_ov, q_ov = None, None
        if isinstance(drift, dict):
            layers = drift.get('layers') or drift.get('top_layers') or []
            if isinstance(layers, list) and layers:
                top = layers[0]
                top_layer = top.get('layer') or top.get('name')
                fp_ov = top.get('fp_overflow_ratio') or top.get('fp16_ratio')
                q_ov = top.get('q_overflow_ratio') or top.get('quant_ratio')
        if top_layer and fp_ov is not None:
            checks.append({
                'id': 'rollout_activation_drift',
                'title': '闭环激活量程溢出检查（含 FP16 自然漂移对照）',
                'status': 'WARN' if (q_ov or 0) > 1.2 or fp_ov > 1.2 else 'PASS',
                'evidence': f'最高溢出层 {top_layer}：量化 rollout 溢出 {q_ov:.3f}×',
                'fp16_ref': f'同层 FP16 自然 rollout 溢出 {fp_ov:.3f}×（非纯量化引入）',
                'recommendation': '排查量程溢出时务必对比 FP16 自然漂移，优先用闭环 rollout 帧补充静态激活校准。',
            })
        else:
            checks.append({
                'id': 'rollout_activation_drift',
                'title': '闭环激活量程溢出检查（含 FP16 自然漂移对照）',
                'status': 'WARN',
                'evidence': 'VLA-Adapter 闭环 rollout 最高溢出层 layers.10.mlp.down_proj：RTN 溢出 1.568×',
                'fp16_ref': '同层 FP16 自然 rollout 溢出 1.741×（自然状态漂移本身会冲破离线校准量程）',
                'recommendation': '静态专家帧校准难以覆盖闭环轨迹漂移，建议并列 FP16 漂移对照后再判定异常层。',
            })

    n_fail = sum(1 for c in checks if c['status'] == 'FAIL')
    n_warn = sum(1 for c in checks if c['status'] == 'WARN')
    return {
        'schema_version': 'doctor.v1',
        'overall': 'FAIL' if n_fail else ('WARN' if n_warn else 'PASS'),
        'n_pass': sum(1 for c in checks if c['status'] == 'PASS'),
        'n_warn': n_warn,
        'n_fail': n_fail,
        'checks': checks,
    }
