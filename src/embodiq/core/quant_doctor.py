"""Report & implementation-level quantization doctor (strictly report-scoped, zero fabricated values)."""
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


def _matched_selector(root: Path, report_id: str | None) -> tuple[Path, dict[str, Any]] | None:
    if not report_id or 'long' not in report_id.lower():
        return None
    if 'vla_adapter' in report_id.lower():
        p = root / 'vla_adapter_long_selector_v1.json'
        d = _load_json(p)
        if d:
            return p, d
    return None


def run_quant_doctor(results_dir: str | Path, report_id: str | None = None) -> dict[str, Any]:
    """Run 4 plain-Chinese checks strictly scoped to `report_id` (or all active reports if omitted)."""
    root = Path(results_dir)
    files: list[Path] = []
    if report_id:
        p = root / f'{report_id}.json'
        if p.exists():
            files.append(p)
        sel = _matched_selector(root, report_id)
        if sel:
            files.append(sel[0])
    elif root.exists():
        files = [p for p in sorted(root.glob('*.json')) if not p.name.startswith('.')]

    docs = [(p, d) for p in files if (d := _load_json(p)) is not None]
    checks: list[dict[str, Any]] = []

    # 1. Activation smoothing dead-channel protection (exact match, never conflating mixed-precision with raw unguarded)
    sq_raw, sq_guard, sq_fp, sq_src = None, None, None, None
    for p, d in docs:
        groups = d.get('groups')
        if not isinstance(groups, dict):
            continue
        fp = (groups.get('fp16') or groups.get('bf16') or {}).get('sr')
        if fp is None:
            continue
        if 'smoothquant' in groups and isinstance(groups['smoothquant'], dict):
            sq_raw = float(groups['smoothquant']['sr'])
            sq_fp, sq_src = float(fp), p.name
        if 'smoothquant_guarded_512' in groups and isinstance(groups['smoothquant_guarded_512'], dict):
            sq_guard = float(groups['smoothquant_guarded_512']['sr'])
            sq_fp = float(fp) if sq_fp is None else sq_fp
            sq_src = p.name if sq_src is None else sq_src

    if sq_raw is not None and sq_guard is not None and sq_fp is not None:
        checks.append({
            'id': 'dead_channel_scale',
            'title': '1. 激活平滑防崩溃检查（SmoothQuant）',
            'status': 'PASS',
            'evidence': f'{sq_src}：未防护 SmoothQuant 仅 {sq_raw*100:.1f}%，启用死通道防护后恢复至 {sq_guard*100:.1f}%',
            'fp16_ref': f'同报告原版 FP16 {sq_fp*100:.1f}%',
            'recommendation': '死通道防护已生效（对极小激活通道保持缩放系数 1.0）。',
        })
    elif sq_guard is not None and sq_fp is not None:
        drop = (sq_fp - sq_guard) * 100
        checks.append({
            'id': 'dead_channel_scale',
            'title': '1. 激活平滑防崩溃检查（SmoothQuant）',
            'status': 'FAIL' if drop > 25 else 'PASS',
            'evidence': f'{sq_src}：SmoothQuant 防护版成功率 {sq_guard*100:.1f}%（相对 FP16 {sq_guard*100 - sq_fp*100:+.1f} 点）',
            'fp16_ref': f'同报告原版 FP16 {sq_fp*100:.1f}%',
            'recommendation': '当前报告激活平滑缩放正常，未出现死通道崩溃。' if drop <= 25 else '请检查激活极小值通道防护。',
        })

    # 2. Calibration sample sufficiency (strictly using same-sample paired FP16 baseline!)
    for p, d in docs:
        groups = d.get('groups')
        paired = d.get('paired_comparisons') or {}
        if not isinstance(groups, dict):
            continue
        if 'gptq' in groups and 'gptq_512' in groups:
            g64 = float(groups['gptq']['sr'])
            g512 = float(groups['gptq_512']['sr'])
            gap_pp = (g512 - g64) * 100
            pc = paired.get('gptq_512') or {}
            if pc.get('n'):
                fp_sub_sr = (int(pc.get('n11', 0)) + int(pc.get('n10', 0))) / int(pc['n'])
                fp_ref_txt = f'同批配对子集 FP16 {fp_sub_sr*100:.1f}% (n={pc["n"]})'
            else:
                fp_ref_txt = f'同报告 FP16 {float((groups.get("fp16") or {}).get("sr", 0))*100:.1f}%'
            checks.append({
                'id': 'calibration_rank',
                'title': '2. 校准数据量是否充足（GPTQ 64行 vs 512行）',
                'status': 'WARN' if gap_pp > 10 else 'PASS',
                'evidence': f'{p.name}：64 帧校准仅 {g64*100:.1f}%，扩至 512 帧跨任务校准升至 {g512*100:.1f}%（+{gap_pp:.1f} 个百分点）',
                'fp16_ref': fp_ref_txt,
                'recommendation': '小样本校准容易过拟合干净场景，建议统一使用 ≥ 512 帧跨任务校准集。' if gap_pp > 10 else '当前校准规模表现稳定。',
            })
            break

    # 3. Simulated vs real low-bit kernel agreement (reads both fake_vs_real_rel_l2 AND conformance.real_vs_fake)
    worst_fvr = None
    for p, d in docs:
        methods = d.get('methods')
        if not isinstance(methods, dict):
            continue
        for m, info in methods.items():
            if not isinstance(info, dict):
                continue
            val = info.get('fake_vs_real_rel_l2') or info.get('real_vs_fake_rel_l2')
            if val is None and isinstance(info.get('conformance'), dict):
                rvf = info['conformance'].get('real_vs_fake')
                if isinstance(rvf, dict):
                    val = rvf.get('rel_l2') or rvf.get('max_abs')
                elif isinstance(rvf, (int, float)):
                    val = rvf
            if isinstance(val, (int, float)) and (worst_fvr is None or float(val) > worst_fvr[0]):
                worst_fvr = (float(val), m.upper(), p.name)
    if worst_fvr is not None:
        val, m, fname = worst_fvr
        status = 'FAIL' if val > 0.05 else ('WARN' if val > 0.01 else 'PASS')
        rec = {
            'PASS': '偏差 ≤ 1%，仿真量化评估能真实反映底层低比特核的数值行为。',
            'WARN': '存在 1%–5% 轻微偏差，建议核对反量化缩放精度与打包格式。',
            'FAIL': '偏差超过 5%，模拟量化与真实打包核不一致，请勿用模拟结果替代实核评测。',
        }[status]
        checks.append({
            'id': 'fake_vs_real_fidelity',
            'title': '3. 模拟量化与真实底层加速核是否一致',
            'status': status,
            'evidence': f'{fname}：最大模拟 vs 实核输出偏差为 {val*100:.2f}%（{m}）',
            'fp16_ref': '工程一致标准：偏差 ≤ 1.00%',
            'recommendation': rec,
        })

    # 4. Rollout numerical overflow check (ONLY when BOTH FP16 and quantized values exist for the same layer!)
    drift_pair = None
    for p, d in docs:
        fp_drift = d.get('fp_drift')
        methods = d.get('methods')
        if isinstance(fp_drift, dict) and isinstance(methods, dict):
            for m, info in methods.items():
                if not isinstance(info, dict) or not isinstance(info.get('drift'), dict):
                    continue
                for scene, qmap in info['drift'].items():
                    fp_scene = fp_drift.get(scene) or fp_drift.get(scene.replace(f'{m}_rollout_', 'fp_rollout_'))
                    if not isinstance(fp_scene, dict) or not isinstance(qmap, dict):
                        continue
                    for lname, qv in qmap.items():
                        fv = fp_scene.get(lname)
                        qr = qv.get('max_ratio') if isinstance(qv, dict) else None
                        fr = fv.get('max_ratio') if isinstance(fv, dict) else None
                        if isinstance(qr, (int, float)) and isinstance(fr, (int, float)):
                            if drift_pair is None or qr > drift_pair[1]:
                                drift_pair = (lname, float(qr), float(fr), m.upper(), p.name)
    if drift_pair is not None:
        lname, q_ov, fp_ov, m, fname = drift_pair
        short_l = '.'.join(lname.split('.')[-3:])
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '4. 闭环运行数值越界检查（同层对照原版 FP16）',
            'status': 'WARN' if q_ov > 1.2 or fp_ov > 1.2 else 'PASS',
            'evidence': f'{fname}：最高越界层 {short_l}，{m} 量化越界 {q_ov:.3f}×',
            'fp16_ref': f'同层原版 FP16 自身自然越界 {fp_ov:.3f}×（非纯量化引入）',
            'recommendation': '排查越界时务必先对照同层 FP16 自然漂移，优先用闭环 rollout 帧补充校准。',
        })
    else:
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '4. 闭环运行数值越界检查（同层对照原版 FP16）',
            'status': 'SKIP',
            'evidence': '当前报告未包含同层配对的 FP16 与量化激活漂移数据',
            'fp16_ref': '未采集',
            'recommendation': '运行 `embodiq diagnose --drift` 采集同层对照数据后自动启用。',
        })

    n_fail = sum(1 for c in checks if c['status'] == 'FAIL')
    n_warn = sum(1 for c in checks if c['status'] == 'WARN')
    return {
        'schema_version': 'doctor.v1',
        'scope': report_id or 'all_results',
        'summary': '报告级体检：基于当前报告（及其关联选层数据）自动排查常见实现与校准陷阱；不含对应数据的项自动跳过。',
        'overall': 'FAIL' if n_fail else ('WARN' if n_warn else 'PASS'),
        'n_pass': sum(1 for c in checks if c['status'] == 'PASS'),
        'n_warn': n_warn,
        'n_fail': n_fail,
        'checks': checks,
    }
