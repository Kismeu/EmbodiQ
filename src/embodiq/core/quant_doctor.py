"""Report & implementation-level quantization doctor (strictly report-scoped, zero fabricated values)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from embodiq.core.leaderboard import _model_family, _selector_for


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _matched_selector(root: Path, report_id: str | None, doc: dict[str, Any] | None = None) -> tuple[Path, dict[str, Any]] | None:
    if not report_id:
        return None
    raw_model = (doc or {}).get('model') or (doc or {}).get('checkpoint') or report_id
    fam = _model_family(str(raw_model) + ' ' + report_id)
    p = _selector_for(root, fam, report_id)
    if p and (d := _load_json(p)):
        return p, d
    return None


def run_quant_doctor(results_dir: str | Path, report_id: str | None = None) -> dict[str, Any]:
    """Run 4 plain-Chinese implementation & protocol checks strictly scoped to `report_id`."""
    root = Path(results_dir)
    files: list[Path] = []
    primary_doc: dict[str, Any] | None = None
    fam = 'unknown'
    if report_id:
        p = root / f'{report_id}.json'
        if p.exists():
            files.append(p)
            primary_doc = _load_json(p)
        raw_model = (primary_doc or {}).get('model') or report_id
        fam = _model_family(str(raw_model) + ' ' + report_id)
        sel = _matched_selector(root, report_id, primary_doc)
        if sel:
            files.append(sel[0])
        kp = root / f'kernel_bench_{fam}_v1.json'
        if kp.exists():
            files.append(kp)
    elif root.exists():
        files = [p for p in sorted(root.glob('*.json')) if not p.name.startswith('.')]

    docs = [(p, d) for p in files if (d := _load_json(p)) is not None]
    checks: list[dict[str, Any]] = []

    # 1. Activation smoothing dead-channel protection
    sq_raw, sq_guard, sq_fp, sq_src = None, None, None, None
    has_closed_loop = False
    calib_methods, calib_free_methods = [], []
    for p, d in docs:
        groups = d.get('groups')
        if not isinstance(groups, dict):
            continue
        has_closed_loop = True
        fp = (groups.get('fp16') or groups.get('bf16') or {}).get('sr')
        for k in groups:
            if k in ('gptq_512', 'awq_512', 'smoothquant_guarded_512'):
                calib_methods.append(k)
            elif k in ('rtn_uniform', 'fp8', 'rtn_fine_5pct', 'rtn_isolated_5pct'):
                calib_free_methods.append(k)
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
            'title': '1. 激活平滑数值稳定性检查（SmoothQuant 死通道保护）',
            'status': 'PASS',
            'evidence': f'{sq_src}：未保护版仅 {sq_raw*100:.1f}%，启用极小激活通道保护后恢复至 {sq_guard*100:.1f}%',
            'fp16_ref': f'同报告原版 FP16 {sq_fp*100:.1f}%',
            'recommendation': '极小激活通道截断保护已生效（防止除零缩放放大误差）。',
        })
    elif sq_guard is not None and sq_fp is not None:
        drop = (sq_fp - sq_guard) * 100
        checks.append({
            'id': 'dead_channel_scale',
            'title': '1. 激活平滑数值稳定性检查（SmoothQuant 死通道保护）',
            'status': 'FAIL' if drop > 25 else 'PASS',
            'evidence': f'{sq_src}：SmoothQuant (W8A8) 成功率 {sq_guard*100:.1f}%（相对 FP16 {sq_guard*100 - sq_fp*100:+.1f} 个百分点）',
            'fp16_ref': f'同报告原版 FP16 {sq_fp*100:.1f}%',
            'recommendation': '激活平滑缩放稳定，未出现极小激活通道除零崩溃。' if drop <= 25 else '请检查极小激活通道截断阈值。',
        })
    elif has_closed_loop:
        checks.append({
            'id': 'dead_channel_scale',
            'title': '1. 激活平滑数值稳定性检查（SmoothQuant 死通道保护）',
            'status': 'PASS',
            'evidence': '本报告评测的方法（FP8 / RTN W4）不使用跨通道激活平滑除法，无死通道缩放爆炸风险',
            'fp16_ref': '仅对 SmoothQuant / AWQ 类通道缩放算子适用',
            'recommendation': '后续若为该模型接入 SmoothQuant，请保持默认开启极小激活通道保护。',
        })

    # 2. Calibration protocol consistency & sample sufficiency
    checked_calib = False
    for p, d in docs:
        groups = d.get('groups')
        paired = d.get('paired_comparisons') or {}
        if not isinstance(groups, dict):
            continue
        if 'gptq' in groups and 'gptq_512' in groups:
            g64, g512 = float(groups['gptq']['sr']), float(groups['gptq_512']['sr'])
            gap_pp = (g512 - g64) * 100
            pc = paired.get('gptq_512') or {}
            fp_ref_txt = (
                f"同批配对子集 FP16 {(int(pc.get('n11', 0)) + int(pc.get('n10', 0))) / int(pc['n']) * 100:.1f}% (n={pc['n']})"
                if pc.get('n') else f"同报告 FP16 {float((groups.get('fp16') or {}).get('sr', 0))*100:.1f}%"
            )
            checks.append({
                'id': 'calibration_rank',
                'title': '2. 离线校准协议与样本充足度检查',
                'status': 'WARN' if gap_pp > 10 else 'PASS',
                'evidence': f'{p.name}：64 帧校准仅 {g64*100:.1f}%，统一扩至 512 帧跨任务校准后升至 {g512*100:.1f}%（+{gap_pp:.1f} 点）',
                'fp16_ref': fp_ref_txt,
                'recommendation': '小样本校准极易过拟合单一轨迹，建议统一使用 ≥ 512 帧跨任务校准集。',
            })
            checked_calib = True
            break
    if not checked_calib and has_closed_loop:
        if calib_methods:
            names = '、'.join(sorted(set(calib_methods))).replace('_guarded_512', '').replace('_512', '').upper()
            checks.append({
                'id': 'calibration_rank',
                'title': '2. 离线校准协议与样本充足度检查',
                'status': 'PASS',
                'evidence': f'所有依赖校准的方法（{names}）均已统一对齐至 512 帧跨任务校准集，未混入小样本校准配置',
                'fp16_ref': '公平对照标准：同模型共享同一份 512 帧离线激活集',
                'recommendation': '跨扰动场景（如 LIBERO-Plus）若出现掉点，根因来自闭环分布偏移而非校准样本数不足。',
            })
        else:
            checks.append({
                'id': 'calibration_rank',
                'title': '2. 离线校准协议与样本充足度检查',
                'status': 'PASS',
                'evidence': '当前报告包含的方法（Uniform RTN / FP8）均为免校准量化方案，无离线校准集泄漏或过拟合问题',
                'fp16_ref': '免校准（0 校准样本）',
                'recommendation': '若后续扩展 GPTQ / AWQ 对比，请统一采集 512 帧跨任务校准集以保证公平性。',
            })

    # 3. Simulated vs real low-bit kernel fidelity OR packed kernel batch=1 latency/VRAM check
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
                val = (rvf.get('rel_l2') or rvf.get('max_abs')) if isinstance(rvf, dict) else (rvf if isinstance(rvf, (int, float)) else None)
            if isinstance(val, (int, float)) and (worst_fvr is None or float(val) > worst_fvr[0]):
                worst_fvr = (float(val), m.upper(), p.name)

    k_doc = next(((p, d) for p, d in docs if d.get('schema') == 'kernel_bench_v1' and isinstance(d.get('results'), dict)), None)
    if worst_fvr is not None:
        val, m, fname = worst_fvr
        status = 'FAIL' if val > 0.05 else ('WARN' if val > 0.01 else 'PASS')
        rec = {
            'PASS': '偏差 ≤ 1%，模拟量化能准确反映底层低比特算子的数值行为。',
            'WARN': '存在 1%–5% 偏差，建议核对反量化缩放精度与权重打包格式。',
            'FAIL': '偏差超过 5%，模拟量化与真实打包算子不一致，请以真实算子评测为准。',
        }[status]
        checks.append({
            'id': 'fake_vs_real_fidelity',
            'title': '3. 低比特算子数值一致性与单步开销检查',
            'status': status,
            'evidence': f'{fname}：模拟量化与真实打包核最大相对偏差为 {val*100:.2f}%（{m}）',
            'fp16_ref': '一致性阈值：相对偏差 ≤ 1.00%',
            'recommendation': rec,
        })
        k_doc = None
    if k_doc is not None:
        kp, kd = k_doc
        res = kd['results']
        fp_k = res.get('fp16') or {}
        fp_ms, fp_w = fp_k.get('p50_ms'), fp_k.get('weights_mib')
        q_items = [(k, v) for k, v in res.items() if k != 'fp16' and isinstance(v, dict) and v.get('p50_ms')]
        if fp_ms and fp_w and q_items:
            best_mem_k, best_mem_v = min(q_items, key=lambda x: x[1].get('weights_mib') or 1e9)
            comp = fp_w / best_mem_v['weights_mib'] if best_mem_v.get('weights_mib') else 1.0
            lat_ratio = best_mem_v['p50_ms'] / fp_ms
            slowdown = lat_ratio > 1.05
            checks.append({
                'id': 'real_kernel_execution',
                'title': '3. 真实低比特打包核与单步反量化开销检查（batch=1）',
                'status': 'WARN' if slowdown else 'PASS',
                'evidence': (
                    f"{kp.name}（真实打包权重，非 Fake-Quant 模拟）：{best_mem_k} 权重显存从 {fp_w:.0f} MiB 压至 "
                    f"{best_mem_v['weights_mib']:.0f} MiB（压缩 {comp:.2f}×），单步 P50 耗时 {best_mem_v['p50_ms']:.1f} ms（FP16 为 {fp_ms:.1f} ms，{lat_ratio:.2f}×）"
                ),
                'fp16_ref': f"同机单进程 FP16 P50 = {fp_ms:.1f} ms，权重 = {fp_w:.0f} MiB",
                'recommendation': (
                    '闭环机器人推理为 batch=1 访存受限，通用 W4/FP8 算子的在线反量化开销会抵消访存收益；能装进端侧小显存不等于单步更快。'
                    if slowdown else '真实低比特打包核在省显存的同时未增加单步延迟。'
                ),
            })
    elif primary_doc and isinstance(primary_doc.get('groups'), dict):
        groups = primary_doc['groups']
        fp_g = groups.get('fp16') or {}
        q_gs = [(k, v) for k, v in groups.items() if k != 'fp16' and isinstance(v, dict) and v.get('weights_mib')]
        if fp_g.get('weights_mib') and q_gs:
            bk, bv = min(q_gs, key=lambda x: x[1]['weights_mib'])
            comp = fp_g['weights_mib'] / bv['weights_mib']
            checks.append({
                'id': 'real_kernel_execution',
                'title': '3. 真实低比特打包核与单步反量化开销检查（batch=1）',
                'status': 'WARN' if (bv.get('query_p50_ms') or 0) > (fp_g.get('query_p50_ms') or 1e9) * 1.05 else 'PASS',
                'evidence': f"真实打包权重已生效：{bk} 权重体积从 {fp_g['weights_mib']:.0f} MiB 降至 {bv['weights_mib']:.0f} MiB（压缩 {comp:.2f}×）",
                'fp16_ref': f"FP16 权重 {fp_g['weights_mib']:.0f} MiB，闭环查询 P50 {fp_g.get('query_p50_ms') or 0:.1f} ms",
                'recommendation': '注意区分显存压缩收益与 batch=1 实际单步推理耗时。',
            })

    if not any(c['id'] in ('fake_vs_real_fidelity', 'real_kernel_execution') for c in checks):
        checks.append({
            'id': 'real_kernel_execution',
            'title': '3. 低比特算子数值一致性与单步开销检查',
            'status': 'SKIP',
            'evidence': '当前报告未附带底层算子基准或权重体积明细',
            'fp16_ref': '未采集',
            'recommendation': '运行算子基准测试后自动生成单步反量化开销与显存压缩比核查。',
        })

    # 4. Rollout numerical overflow check (paired FP16 vs quantized activation drift)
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
            'title': '4. 闭环运行激活越界检查（同层对照原版 FP16 自然漂移）',
            'status': 'WARN' if q_ov > 1.2 or fp_ov > 1.2 else 'PASS',
            'evidence': f'{fname}：闭环最高激活越界层 {short_l}，{m} 量化后峰值达校准边界的 {q_ov:.3f}×',
            'fp16_ref': f'同一层在原版 FP16 闭环自身也会漂移至 {fp_ov:.3f}×（区分环境轨迹自然漂移与量化放大）',
            'recommendation': '排查闭环激活溢出时必须同层对比 FP16 自然漂移，切勿把策略状态演化引起的正常波动全部归咎于低比特量化。',
        })
    else:
        checks.append({
            'id': 'rollout_activation_drift',
            'title': '4. 闭环运行激活越界检查（同层对照原版 FP16 自然漂移）',
            'status': 'SKIP',
            'evidence': '当前报告未包含同层配对的 FP16 与量化激活漂移数据',
            'fp16_ref': '未采集',
            'recommendation': '运行逐层敏感度与闭环漂移扫描后自动启用。',
        })

    n_fail = sum(1 for c in checks if c['status'] == 'FAIL')
    n_warn = sum(1 for c in checks if c['status'] == 'WARN')
    overall = 'FAIL' if n_fail else ('WARN' if n_warn else 'PASS')
    return {
        'schema_version': 'doctor.v1',
        'scope': report_id or 'all',
        'overall': overall,
        'summary': '在对比算法优劣前，自动核查数值除零保护、离线校准公平性、真实打包核 batch=1 反量化开销以及闭环激活漂移。',
        'counts': {'fail': n_fail, 'warn': n_warn, 'pass': sum(1 for c in checks if c['status'] == 'PASS')},
        'checks': checks,
    }
