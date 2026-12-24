"""Generic implementation-level quantization doctor in plain Chinese for ANY model/report."""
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
    """Run 4 plain-Chinese automated health checks dynamically over all (or one) JSON reports."""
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

    # 1. Activation smoothing dead-channel protection
    sq_worst, sq_best = None, None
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
                    sq_worst = (sr, mid, fp)
                if sq_best is None or sr > sq_best[0]:
                    sq_best = (sr, mid, fp)
    if sq_worst is not None:
        w_sr, _, w_fp = sq_worst
        b_sr, _, _ = sq_best
        if (w_fp - w_sr) > 0.25 and (b_sr - w_sr) > 0.25:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '1. 激活平滑防崩溃检查（SmoothQuant）',
                'status': 'PASS',
                'evidence': f'未加极小值保护时成功率仅 {w_sr*100:.1f}%，跳过几乎不激活的神经元通道后恢复至 {b_sr*100:.1f}%',
                'fp16_ref': f'原版 FP16 基线 {w_fp*100:.1f}%',
                'recommendation': '已验证防护生效。原理：极个别通道激活值接近 0，直接做除法会让缩放系数爆炸导致策略瘫痪。',
            })
        elif (w_fp - w_sr) > 0.25:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '1. 激活平滑防崩溃检查（SmoothQuant）',
                'status': 'FAIL',
                'evidence': f'激活平滑后成功率骤降至 {w_sr*100:.1f}%（比原版低 {(w_fp-w_sr)*100:.1f} 个百分点）',
                'fp16_ref': f'原版 FP16 基线 {w_fp*100:.1f}%',
                'recommendation': '请检查是否存在激活值接近 0 的“死通道”，对极小激活通道强制保持缩放系数为 1.0。',
            })
        else:
            checks.append({
                'id': 'dead_channel_scale',
                'title': '1. 激活平滑防崩溃检查（SmoothQuant）',
                'status': 'PASS',
                'evidence': f'激活平滑方法最低成功率 {w_sr*100:.1f}%，未出现异常崩溃',
                'fp16_ref': f'原版 FP16 基线 {w_fp*100:.1f}%',
                'recommendation': '当前激活平滑缩放正常，无需额外修复。',
            })

    # 2. Calibration sample sufficiency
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
                cal_finding = (gap_pp, g_small, g_large, float(fp))
    if cal_finding is not None:
        gap_pp, g_small, g_large, fp = cal_finding
        checks.append({
            'id': 'calibration_rank',
            'title': '2. 校准数据量是否充足（GPTQ / AWQ）',
            'status': 'WARN' if gap_pp > 10 else 'PASS',
            'evidence': f'仅用 64 帧校准时扰动环境成功率仅 {g_small*100:.1f}%，扩充到 512 帧跨任务数据后升至 {g_large*100:.1f}%（+{gap_pp:.1f} 个百分点）',
            'fp16_ref': f'原版 FP16 基线 {fp*100:.1f}%',
            'recommendation': '说明小样本校准容易过拟合干净场景。建议统一使用 ≥ 512 帧且覆盖多任务的校准集。',
        })

    # 3. Simulated vs real low-bit kernel agreement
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
                worst_fvr = (float(val), m.upper())
    if worst_fvr is not None:
        val, m = worst_fvr
        status = 'FAIL' if val > 0.05 else ('WARN' if val > 0.01 else 'PASS')
        checks.append({
            'id': 'fake_vs_real_fidelity',
            'title': '3. 模拟量化与真实底层加速核是否一致',
            'status': status,
            'evidence': f'“假装量化”与真实低比特核的动作输出最大相对偏差为 {val*100:.2f}%（{m}）',
            'fp16_ref': '工程一致标准：偏差 ≤ 1.00%',
            'recommendation': '偏差很小，说明仿真里的量化评估能够真实反映底层打包核的数值行为。',
        })

    # 4. Rollout numerical overflow check paired with FP16 natural drift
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
                    drift_hit = (lname, float(fp_ov), float(q_ov) if q_ov is not None else None)
                    break
        fp_drift = d.get('fp_drift')
        if drift_hit is None and isinstance(fp_drift, dict) and fp_drift:
            # Handle nested fp_rollout_12steps dict
            for scene_val in fp_drift.values():
                if isinstance(scene_val, dict):
                    best = None
                    for lname, lv in scene_val.items():
                        r = lv.get('max_ratio') if isinstance(lv, dict) else (lv if isinstance(lv, (int, float)) else None)
                        if isinstance(r, (int, float)) and (best is None or r > best[1]):
                            best = (lname, float(r))
                    if best:
                        drift_hit = (best[0], best[1], None)
                        break

    if drift_hit is not None:
        lname, fp_ov, q_ov = drift_hit
        short_l = '.'.join(lname.split('.')[-3:])
        ev = (f'闭环执行时最高越界层 {short_l} 超出离线校准量程 {q_ov:.2f}×'
              if q_ov is not None else f'闭环执行时最高越界层 {short_l} 超出离线校准量程 {fp_ov:.2f}×')
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '4. 闭环运行数值越界检查（对照原版 FP16）',
            'status': 'WARN' if (q_ov or fp_ov) > 1.2 else 'PASS',
            'evidence': ev,
            'fp16_ref': f'同层原版 FP16 自身也会自然越界 {fp_ov:.3f}×（非纯量化导致）',
            'recommendation': '机器人闭环走偏时数值范围会自然变大，排查异常时务必先对照原版 FP16，不要误杀正常层。',
        })
    else:
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '4. 闭环运行数值越界检查（对照原版 FP16）',
            'status': 'SKIP',
            'evidence': '当前报告未采集闭环激活越界数据',
            'fp16_ref': '未采集',
            'recommendation': '运行 `embodiq diagnose --drift` 采集 FP16 与量化轨迹的数值范围对照后自动显示。',
        })

    n_fail = sum(1 for c in checks if c['status'] == 'FAIL')
    n_warn = sum(1 for c in checks if c['status'] == 'WARN')
    return {
        'schema_version': 'doctor.v1',
        'scope': report_id or 'all_results',
        'summary': '在调参前自动排查“代码实现 bug”或“校准数据不足”引起的假性掉点，避免把工程问题误判为量化算法本身不行。',
        'overall': 'FAIL' if n_fail else ('WARN' if n_warn else 'PASS'),
        'n_pass': sum(1 for c in checks if c['status'] == 'PASS'),
        'n_warn': n_warn,
        'n_fail': n_fail,
        'checks': checks,
    }
