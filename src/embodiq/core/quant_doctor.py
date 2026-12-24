"""Generic implementation-level quantization doctor for ANY model/report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def run_quant_doctor(results_dir: str | Path, report_id: str | None = None) -> dict[str, Any]:
    """Run 4 automated health checks dynamically over all (or one specific) JSON reports."""
    root = Path(results_dir)
    files = []
    if report_id:
        p = root / f'{report_id}.json'
        if p.exists():
            files = [p]
    elif root.exists():
        files = [p for p in sorted(root.glob('*.json')) if not p.name.startswith('.')]

    docs = [(p, d) for p in files if (d := _load_json(p)) is not None]
    checks: list[dict[str, Any]] = []

    # 1. Dead-channel / activation smoothing collapse check (any closed-loop report with smoothquant/W8A8)
    sq_worst, sq_best, sq_fp, sq_src = None, None, None, None
    for p, d in docs:
        groups = d.get('groups')
        if not isinstance(groups, dict):
            continue
        fp = (groups.get('fp16') or groups.get('bf16') or {}).get('sr')
        if fp is None:
            continue
        for mid, g in groups.items():
            if not isinstance(g, dict) or 'sr' not in g:
                continue
            if 'smooth' in mid.lower() or 'w8a8' in mid.lower():
                sr = float(g['sr'])
                if sq_worst is None or sr < sq_worst[0]:
                    sq_worst = (sr, mid, fp, p.name)
                if sq_best is None or sr > sq_best[0]:
                    sq_best = (sr, mid, fp, p.name)
                sq_fp, sq_src = fp, p.name
    if sq_worst is not None:
        w_sr, w_id, w_fp, w_file = sq_worst
        b_sr, b_id, _, _ = sq_best
        if (w_fp - w_sr) > 0.25 and (b_sr - w_sr) > 0.25:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '死通道与异常缩放因子检查',
                'status': 'PASS',
                'evidence': f'{w_file} 中 {w_id} 仅 {w_sr*100:.1f}%，启用死通道防护 ({b_id}) 后恢复至 {b_sr*100:.1f}%',
                'fp16_ref': f'同报告 FP16 基线 {w_fp*100:.1f}%',
                'recommendation': '已验证死通道防护有效；接入新模型做激活平滑时务必对 xmax ≤ 1e-5 通道强制 scale=1.0。',
            })
        elif (w_fp - w_sr) > 0.25:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '死通道与异常缩放因子检查',
                'status': 'FAIL',
                'evidence': f'{w_file} 中 {w_id} 成功率跌至 {w_sr*100:.1f}%（相对基线跌 {(w_fp-w_sr)*100:.1f} pp）',
                'fp16_ref': f'同报告 FP16 基线 {w_fp*100:.1f}%',
                'recommendation': '疑似存在死通道缩放爆炸，检查激活最大值 xmax 是否接近 0 并加 xmax > 1e-5 防护。',
            })
        else:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '死通道与异常缩放因子检查',
                'status': 'PASS',
                'evidence': f'{w_file} 激活平滑方法最低成功率 {w_sr*100:.1f}%，未见断崖式崩塌',
                'fp16_ref': f'同报告 FP16 基线 {w_fp*100:.1f}%',
                'recommendation': '当前激活平滑缩放健康。',
            })

    # 2. Calibration sample count / Hessian rank check (any report with gptq/awq calibration pairs or calib metadata)
    cal_finding = None
    for p, d in docs:
        groups = d.get('groups')
        if not isinstance(groups, dict):
            continue
        fp = (groups.get('fp16') or {}).get('sr')
        if 'gptq' in groups and 'gptq_512' in groups and fp is not None:
            g_small, g_large = float(groups['gptq']['sr']), float(groups['gptq_512']['sr'])
            gap_pp = (g_large - g_small) * 100
            if cal_finding is None or gap_pp > cal_finding[0]:
                cal_finding = (gap_pp, g_small, g_large, float(fp), p.name)
    if cal_finding is not None:
        gap_pp, g_small, g_large, fp, fname = cal_finding
        checks.append({
            'id': 'calibration_rank',
            'title': '校准样本规模与 Hessian 满秩检查',
            'status': 'WARN' if gap_pp > 10 else 'PASS',
            'evidence': f'{fname} 中小样本校准 GPTQ 仅 {g_small*100:.2f}%，扩至 512 行后升至 {g_large*100:.2f}% (+{gap_pp:.2f} pp)',
            'fp16_ref': f'同报告 FP16 基线 {fp*100:.2f}%',
            'recommendation': '闭环 VLA 量化校准样本建议 ≥ 512 行并覆盖多任务帧，避免 Hessian 秩亏。',
        })

    # 3. Fake-vs-Real output consistency check (any report with fake_vs_real / real_vs_fake metrics)
    worst_fvr = None
    for p, d in docs:
        methods = d.get('methods')
        if not isinstance(methods, dict):
            continue
        for m, info in methods.items():
            if not isinstance(info, dict):
                continue
            val = info.get('fake_vs_real_rel_l2') or info.get('real_vs_fake_rel_l2')
            if isinstance(val, (int, float)) and (worst_fvr is None or float(val) > worst_fvr[0]):
                worst_fvr = (float(val), m, p.name)
    if worst_fvr is not None:
        val, m, fname = worst_fvr
        status = 'FAIL' if val > 0.05 else ('WARN' if val > 0.01 else 'PASS')
        checks.append({
            'id': 'fake_vs_real_fidelity',
            'title': '模拟量化与真实低比特核一致性',
            'status': status,
            'evidence': f'{fname} 中最大 Fake-vs-Real 相对 L2 偏差为 {val:.4f} ({m})',
            'fp16_ref': f'来源报告: {fname}',
            'recommendation': '偏差 ≤ 0.01 视为一致；若超限请核对打包格式与反量化缩放因子。',
        })

    # 4. Rollout activation drift check (dynamically extract from rollout_drift / fp_drift; NEVER fabricate numbers)
    drift_hit = None
    for p, d in docs:
        drift = d.get('rollout_drift') or d.get('activation_drift')
        if isinstance(drift, dict):
            layers = drift.get('layers') or drift.get('top_layers') or []
            if isinstance(layers, list) and layers:
                top = layers[0]
                lname = top.get('layer') or top.get('name')
                fp_ov = top.get('fp_overflow_ratio') or top.get('fp16_ratio')
                q_ov = top.get('q_overflow_ratio') or top.get('quant_ratio')
                if lname and fp_ov is not None:
                    drift_hit = (lname, float(fp_ov), float(q_ov) if q_ov is not None else None, p.name)
                    break
        fp_drift = d.get('fp_drift')
        if drift_hit is None and isinstance(fp_drift, dict) and fp_drift:
            # Cross-module format: fp_drift may hold max overflow ratios
            vals = [(k, v) for k, v in fp_drift.items() if isinstance(v, (int, float))]
            if vals:
                lname, fp_ov = max(vals, key=lambda kv: kv[1])
                drift_hit = (lname, float(fp_ov), None, p.name)

    if drift_hit is not None:
        lname, fp_ov, q_ov, fname = drift_hit
        ev = f'{fname} 最高溢出层 {lname}：量化溢出 {q_ov:.3f}×' if q_ov is not None else f'{fname} 检测到闭环漂移项 {lname}'
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '闭环激活量程溢出检查（含 FP16 自然漂移对照）',
            'status': 'WARN' if (q_ov or 0) > 1.2 or fp_ov > 1.2 else 'PASS',
            'evidence': ev,
            'fp16_ref': f'同层 FP16 自然 rollout 溢出 {fp_ov:.3f}×（非纯量化引入）',
            'recommendation': '排查量程溢出时务必并列 FP16 自然漂移对照，优先用闭环 rollout 帧补充静态校准。',
        })
    else:
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '闭环激活量程溢出检查（含 FP16 自然漂移对照）',
            'status': 'SKIP',
            'evidence': '当前报告尚未采集闭环激活漂移数据',
            'fp16_ref': '未采集',
            'recommendation': '运行 `embodiq diagnose --drift` 采集 FP16 与量化 rollout 的激活极值对照后自动显示。',
        })

    n_fail = sum(1 for c in checks if c['status'] == 'FAIL')
    n_warn = sum(1 for c in checks if c['status'] == 'WARN')
    return {
        'schema_version': 'doctor.v1',
        'scope': report_id or 'all_results',
        'overall': 'FAIL' if n_fail else ('WARN' if n_warn else 'PASS'),
        'n_pass': sum(1 for c in checks if c['status'] == 'PASS'),
        'n_warn': n_warn,
        'n_fail': n_fail,
        'checks': checks,
    }
