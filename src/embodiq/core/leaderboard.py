"""Single-source Python aggregator for EmbodiQ leaderboard & unified reports."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

DATACENTER_PATTERNS = ('a100', 'a800', 'h100', 'h200', 'h800', 'b200', 'l40', 'v100')

METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    'fp16': {'label': 'FP16 基线', 'family': 'baseline', 'precision': 'FP16 / BF16', 'kernel_id': 'fp16', 'is_baseline': True, 'protocol_note': '原版全精度对照基线'},
    'fp_fp': {'label': 'FP16 基线', 'family': 'baseline', 'precision': 'FP16 / BF16', 'kernel_id': 'fp16', 'is_baseline': True, 'protocol_note': '原版全精度对照基线'},
    'rtn_uniform': {'label': 'Uniform RTN (W4G128)', 'family': 'rtn', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '全候选层均匀 4-bit 舍入量化（免校准）'},
    'rtn_isolated_5pct': {'label': 'RTN W4 + 单层敏感度选层 (5% BF16)', 'family': 'rtn_mixed', 'precision': 'W4 + 5% BF16', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '按单层孤立量化误差保留 5% 参数为 BF16'},
    'rtn_fine_5pct': {'label': 'RTN W4 + 跨层交互选层 (5% BF16)', 'family': 'rtn_mixed', 'precision': 'W4 + 5% BF16', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '按全量化边际恢复收益与二阶跨层交互修正保留 5% 参数为 BF16'},
    'gptq': {'label': 'GPTQ (W4G128 · 64帧校准)', 'family': 'gptq', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '早期小样本 64 帧离线校准'},
    'gptq_512': {'label': 'GPTQ (W4G128)', 'family': 'gptq', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '统一 512 帧跨任务二阶误差补偿离线校准'},
    'awq_512': {'label': 'AWQ (W4G128)', 'family': 'awq', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '统一 512 帧显著激活通道缩放离线校准'},
    'fp8': {'label': 'FP8 (E4M3)', 'family': 'fp8', 'precision': 'FP8 E4M3', 'kernel_id': 'fp8_e4m3fn', 'protocol_note': '权重与激活 E4M3 浮点量化（免校准）'},
    'smoothquant': {'label': 'SmoothQuant (W8A8 · 无死通道保护)', 'family': 'smoothquant', 'precision': 'W8A8', 'kernel_id': 'smoothquant_int8', 'protocol_note': '未加极小激活通道截断保护'},
    'smoothquant_guarded_512': {'label': 'SmoothQuant (W8A8)', 'family': 'smoothquant', 'precision': 'W8A8', 'kernel_id': 'smoothquant_int8', 'protocol_note': '统一 512 帧校准 · 含极小激活通道截断保护'},
    'smoothquant_fine_5pct': {'label': 'SmoothQuant + 跨层交互选层 (5% BF16)', 'family': 'smoothquant', 'precision': 'W8 + 5% BF16', 'kernel_id': 'smoothquant_int8', 'protocol_note': '保留 5% 参数为 BF16'},
    'q_fp': {'label': '视觉量化 + FP16 语言', 'family': 'ablation', 'precision': 'W4/FP16', 'kernel_id': None, 'protocol_note': '模块级消融'},
    'fp_q': {'label': 'FP16 视觉 + 语言量化', 'family': 'ablation', 'precision': 'FP16/W4', 'kernel_id': None, 'protocol_note': '模块级消融'},
    'q_q': {'label': '全模块量化 (W4)', 'family': 'ablation', 'precision': 'W4', 'kernel_id': 'rtn_tinygemm', 'protocol_note': '模块级消融'},
}


def classify_hardware(device_name: str | None) -> str:
    if not device_name or device_name.lower().startswith('unknown'):
        return 'unknown'
    low = device_name.lower()
    return 'datacenter_ref' if any(tag in low for tag in DATACENTER_PATTERNS) else 'edge'


def wilson_ci95(k: int, n: int) -> list[float] | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log(1.0 - p)
    lg_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
    return min(1.0, total)


def clopper_pearson_ucb95(k: int, n: int, alpha: float = 0.05) -> float | None:
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    if k <= 0:
        return round(1.0 - alpha ** (1.0 / n), 4)
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def risk_gate(n10: int | None, n_fp_ok: int, limit: float = 0.05, valid: bool = True) -> dict[str, Any]:
    if not valid:
        return {'status': 'invalid', 'crr': None, 'ucb95': None, 'n_fp_ok': n_fp_ok, 'limit': limit}
    if n10 is None or n_fp_ok <= 0:
        return {'status': 'insufficient', 'crr': None, 'ucb95': None, 'n_fp_ok': n_fp_ok, 'limit': limit}
    crr = round(n10 / n_fp_ok, 4)
    ucb = clopper_pearson_ucb95(n10, n_fp_ok)
    if crr > limit:
        status = 'fail'
    elif ucb is not None and ucb <= limit:
        status = 'pass'
    else:
        status = 'insufficient'
    return {'status': status, 'crr': crr, 'ucb95': ucb, 'n_fp_ok': n_fp_ok, 'limit': limit}


def _model_family(name: str) -> str:
    low = name.lower()
    if 'vla-adapter' in low or 'vla_adapter' in low:
        return 'vla_adapter'
    if 'openvla' in low:
        return 'openvla'
    if 'fastwam' in low:
        return 'fastwam'
    return Path(name).name.lower().split()[0] if name else 'unknown'


def _clean_model(name: str) -> str:
    low = name.lower()
    if 'vla-adapter' in low or 'vla_adapter' in low:
        return 'VLA-Adapter'
    if 'openvla' in low:
        return 'OpenVLA-7B'
    if 'fastwam' in low:
        return 'FastWAM'
    return Path(name).name if '/' in name else name


def _clean_benchmark(raw_bench: str | None, suite: str | None) -> tuple[str, str]:
    bench = (raw_bench or '').lower()
    ts = (suite or '').lower()
    if 'plus' in bench or 'plus' in ts:
        return 'LIBERO-Plus', suite or 'libero_plus'
    if 'spatial' in ts:
        return 'LIBERO-Spatial', suite or 'libero_spatial'
    if 'object' in ts:
        return 'LIBERO-Object', suite or 'libero_object'
    if 'goal' in ts:
        return 'LIBERO-Goal', suite or 'libero_goal'
    if 'libero_10' in ts or 'libero_long' in ts or bench == 'libero':
        return 'LIBERO-Long', suite or 'libero_10'
    return raw_bench or suite or 'Unknown', suite or raw_bench or 'default'


def _method_meta(method_id: str, raw_label: str | None = None) -> dict[str, Any]:
    meta = METHOD_REGISTRY.get(method_id)
    if meta:
        return dict(meta)
    return {
        'label': raw_label or method_id,
        'family': method_id.split('_')[0],
        'precision': 'custom',
        'kernel_id': None,
        'is_baseline': method_id in {'fp16', 'bf16', 'fp32', 'baseline'},
    }


def _safe_load(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _load_kernels(results_dir: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob('kernel_bench_*.json')):
        data = _safe_load(path)
        if not data:
            continue
        device = data.get('device') or 'Unknown GPU'
        ckpt = data.get('checkpoint', path.stem)
        fam = _model_family(ckpt + ' ' + path.stem)
        model = _clean_model(ckpt if fam != 'unknown' else path.stem)
        res = data.get('results') or {}
        fp_p50 = (res.get('fp16') or {}).get('p50_ms')
        for kid, item in res.items():
            if not isinstance(item, dict) or item.get('status') not in {None, 'ok'}:
                continue
            p50 = item.get('p50_ms')
            row = {
                'report_id': path.stem,
                'model': model,
                'model_family': fam,
                'kernel_id': kid,
                'label': item.get('label', kid),
                'device': device,
                'hardware_tier': data.get('hardware_tier') or classify_hardware(device),
                'batch_size': data.get('batch_size', 1),
                'p50_ms': p50,
                'p95_ms': item.get('p95_ms'),
                'weights_mib': item.get('weights_mib'),
                'peak_vram_mib': item.get('peak_alloc_mib') or item.get('peak_vram_mib'),
                'speedup_vs_fp16': round(fp_p50 / p50, 3) if fp_p50 and p50 else None,
            }
            lookup[(fam, kid)] = row
            rows.append(row)
    return lookup, rows


def _extract_closed_loop(path: Path, data: dict[str, Any], kernel_lookup: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    groups = data.get('groups') or data.get('cells')
    if not isinstance(groups, dict) or not groups:
        return []
    raw_model = data.get('model') or data.get('checkpoint') or path.stem
    model = _clean_model(raw_model)
    fam = _model_family(raw_model + ' ' + path.stem)
    benchmark, task_set = _clean_benchmark(data.get('benchmark'), data.get('task_suite') or data.get('suite'))
    # Do NOT silently fabricate A800 when device is missing; only inherit matched kernel device if same workspace A800 bench.
    raw_device = data.get('device') or data.get('hardware')
    paired_map = data.get('paired_comparisons') if isinstance(data.get('paired_comparisons'), dict) else {}
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d') if path.exists() else datetime.now(timezone.utc).strftime('%Y-%m-%d')

    fp_key = next((k for k in ('fp16', 'fp_fp', 'bf16', 'baseline') if k in groups), None)
    fp_sr = groups[fp_key].get('sr') if fp_key and isinstance(groups[fp_key], dict) else None

    entries: list[dict[str, Any]] = []
    for mid, g in groups.items():
        if not isinstance(g, dict) or 'n' not in g or 'sr' not in g:
            continue
        meta = _method_meta(mid, g.get('label'))
        n = int(g['n'])
        success = int(g.get('success', round(float(g['sr']) * n)))
        sr = round(float(g['sr']), 4)
        ci = wilson_ci95(success, n)

        pc = paired_map.get(mid) if isinstance(paired_map.get(mid), dict) else None
        if meta.get('is_baseline'):
            paired = {'n': n, 'n11': success, 'n10': 0, 'n01': 0, 'n00': n - success,
                      'delta_sr': 0.0, 'delta_ci95': [0.0, 0.0], 'p_value': 1.0,
                      'n10_tasks': [], 'gate': {'status': 'baseline', 'crr': 0.0, 'ucb95': 0.0, 'n_fp_ok': success, 'limit': 0.05}}
            val_status = 'VALID'
        elif pc:
            n11, n10, n01, n00 = int(pc.get('n11', 0)), int(pc.get('n10', 0)), int(pc.get('n01', 0)), int(pc.get('n00', 0))
            pc_n = int(pc.get('n', n))
            raw_val = (pc.get('validation') or {}).get('status')
            counts_ok = (n11 + n10 + n01 + n00) == pc_n
            val_status = raw_val if raw_val else ('VALID' if counts_ok else 'UNVALIDATED')
            if not counts_ok:
                val_status = 'INVALID'
            n10_tasks = [t['task_id'] for t in (pc.get('by_task') or []) if t.get('n10', 0) > 0]
            paired = {
                'n': pc_n,
                'n11': n11, 'n10': n10, 'n01': n01, 'n00': n00,
                'delta_sr': round(float(pc.get('delta_sr', 0.0)), 4),
                'delta_ci95': [round(float(x), 4) for x in pc['delta_ci95']] if pc.get('delta_ci95') else None,
                'p_value': round(float(pc['p_value']), 5) if pc.get('p_value') is not None else None,
                'n10_tasks': n10_tasks,
                'gate': risk_gate(n10, n11 + n10, valid=(val_status != 'INVALID')),
            }
        else:
            paired = None
            val_status = 'UNPAIRED'

        kid = meta.get('kernel_id')
        kinfo = kernel_lookup.get((fam, kid)) if kid else None
        hardware = raw_device or (kinfo['device'] if kinfo else 'Unknown GPU')

        entries.append({
            'id': f'{path.stem}:{mid}',
            'report_id': path.stem,
            'model': model,
            'model_family': fam,
            'benchmark': benchmark,
            'task_set': task_set,
            'hardware': hardware,
            'method_id': mid,
            'method_label': meta['label'],
            'method_family': meta['family'],
            'precision': meta['precision'],
            'protocol_note': meta.get('protocol_note', ''),
            'is_baseline': bool(meta.get('is_baseline')),
            'is_primary': True,
            'superseded_by': None,
            'n': n,
            'success': success,
            'sr': sr,
            'ci95': ci,
            'delta_sr': round(sr - float(fp_sr), 4) if fp_sr is not None else None,
            'mean_env_steps': g.get('mean_env_steps'),
            'query_p50_ms': g.get('query_p50_ms'),
            'weights_mib': g.get('weights_mib'),
            'peak_vram_mib': g.get('peak_vram_mib'),
            'by_category': g.get('by_category'),
            'paired': paired,
            'kernel': kinfo,
            'provenance': {
                'file': path.name,
                'date': mtime,
                'seed': data.get('seed'),
                'validation_status': val_status,
                'hardware_tier': classify_hardware(hardware),
            },
        })
    return entries


def _report_kind(path: Path, data: dict[str, Any]) -> str:
    if path.name.startswith('kernel_bench_'):
        return 'kernel_bench'
    if 'groups' in data or 'cells' in data:
        return 'closed_loop'
    if 'candidate_layers' in data or 'taylor' in data:
        return 'layer_selector'
    if 'keep_bf16' in data:
        return 'recipe'
    if 'methods' in data and 'fp_drift' in data:
        return 'cross_module'
    return 'diagnostic'


def _selector_for(root: Path, fam: str, report_id: str) -> Path | None:
    rid = report_id.lower()
    candidates: list[str] = []
    if 'liberoplus' in rid or 'plus' in rid:
        candidates.append(f'{fam}_liberoplus_selector_v1.json')
    elif 'long' in rid:
        if fam == 'openvla':
            candidates.extend(['openvla7b_long_selector_v1.json', 'openvla_long_selector_v1.json'])
        candidates.append(f'{fam}_long_selector_v1.json')
    elif 'spatial' in rid:
        candidates.append(f'{fam}_spatial_selector_v1.json')
    candidates.append(f'{report_id}_selector_v1.json')
    for name in candidates:
        p = root / name
        if p.exists():
            return p
    return None



def _platform_report_to_closed_loop(run_dir: Path, doc: dict[str, Any]) -> list[tuple[str, Path, dict[str, Any]]]:
    """Convert a completed `embodiq/pipeline-report/1` run into standard `closed_loop_v1` virtual documents."""
    if doc.get('schema') != 'embodiq/pipeline-report/1' or not doc.get('complete'):
        return []
    cells = doc.get('cells')
    if not isinstance(cells, list) or not cells:
        return []
    from embodiq.core.compare import compare_runs
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in cells:
        if isinstance(c, dict) and c.get('model') and c.get('suite') and c.get('n_episodes'):
            by_pair.setdefault((str(c['model']), str(c['suite'])), []).append(c)
    out: list[tuple[str, Path, dict[str, Any]]] = []
    run_id = str(doc.get('run_id') or run_dir.name)
    for (model_id, suite), rows in sorted(by_pair.items()):
        groups: dict[str, Any] = {}
        paired: dict[str, Any] = {}
        fp_dir = run_dir / 'results' / 'fp16' / model_id
        for c in rows:
            mid = str(c['method'])
            n = int(c['n_episodes'])
            succ = int(c.get('n_success') or 0)
            sr = float(c['success_rate']) if c.get('success_rate') is not None else (succ / n if n else 0.0)
            nvml_gib = c.get('steady_nvml_gib') or c.get('steady_alloc_gib')
            groups[mid] = {
                'n': n,
                'success': succ,
                'sr': sr,
                'query_p50_ms': round(float(c['query_ms']), 2) if c.get('query_ms') is not None else None,
                'peak_vram_mib': round(float(nvml_gib) * 1024.0, 1) if nvml_gib is not None else None,
            }
            var_dir = run_dir / 'results' / mid / model_id
            if mid != 'fp16' and (fp_dir / suite).is_dir() and (var_dir / suite).is_dir():
                try:
                    paired[mid] = compare_runs(fp_dir, var_dir)
                except Exception:
                    pass
        rid = f'run_{run_id}_{model_id}_{suite}' if len(by_pair) > 1 else f'run_{run_id}'
        virtual = {
            'schema': 'closed_loop_v1',
            'status': 'completed',
            'run_id': run_id,
            'model': model_id,
            'benchmark': 'libero',
            'task_suite': suite,
            'groups': groups,
            'paired_comparisons': paired,
        }
        out.append((rid, run_dir / 'report' / 'report.json', virtual))
    return out


def build_leaderboard(results_dir: str | Path) -> dict[str, Any]:
    root = Path(results_dir)
    kernel_lookup, kernels = _load_kernels(root) if root.exists() else ({}, [])
    entries: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    errors: list[str] = []

    if root.exists():
        for path in sorted(root.glob('*.json')):
            if path.name.startswith('.'):
                continue
            data = _safe_load(path)
            if data is None:
                errors.append(f'无法解析 JSON: {path.name}')
                continue
            kind = _report_kind(path, data)
            if kind != 'closed_loop':
                continue
            row_list = _extract_closed_loop(path, data, kernel_lookup)
            if not row_list:
                continue
            entries.extend(row_list)
            raw_model = data.get('model') or data.get('checkpoint') or path.stem
            model_name = _clean_model(raw_model)
            fam = _model_family(raw_model + ' ' + path.stem)
            bench_name, ts = _clean_benchmark(data.get('benchmark'), data.get('task_suite') or data.get('suite'))
            ns = [r['n'] for r in row_list]
            min_n, max_n = min(ns), max(ns)
            n_label = f'n={max_n}' if min_n == max_n else f'n={min_n}–{max_n}'
            has_sel = _selector_for(root, fam, path.stem) is not None
            tabs = ['overview'] + (['layers'] if has_sel else []) + ['doctor', 'compare']
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d') if path.exists() else datetime.now(timezone.utc).strftime('%Y-%m-%d')
            reports.append({
                'report_id': path.stem,
                'file': path.name,
                'kind': kind,
                'title': f'{bench_name}（{n_label} · {len(row_list)} 配置）',
                'group': model_name,
                'available_tabs': tabs,
                'model': model_name,
                'model_family': fam,
                'benchmark': bench_name,
                'task_set': ts,
                'n_entries': len(row_list),
                'min_n': min_n,
                'max_n': max_n,
                'has_selector': has_sel,
                'is_primary': True,
                'superseded_by': None,
                'date': mtime,
            })

        plat_root = root / 'platform'
        if plat_root.is_dir():
            for rep_file in sorted(plat_root.glob('*/report/report.json')):
                pdata = _safe_load(rep_file)
                if not pdata:
                    continue
                for rid, src_path, vdoc in _platform_report_to_closed_loop(rep_file.parents[1], pdata):
                    vpath = root / f'{rid}.json'
                    row_list = _extract_closed_loop(vpath if vpath.exists() else Path(f'{rid}.json'), vdoc, kernel_lookup)
                    if not row_list:
                        continue
                    mtime = datetime.fromtimestamp(src_path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d')
                    for e in row_list:
                        e['provenance']['date'] = mtime
                        e['provenance']['file'] = f'platform/{rep_file.parents[1].name}/report/report.json'
                    entries.extend(row_list)
                    raw_model = vdoc.get('model') or rid
                    model_name = _clean_model(raw_model)
                    fam = _model_family(raw_model + ' ' + rid)
                    bench_name, ts = _clean_benchmark(vdoc.get('benchmark'), vdoc.get('task_suite'))
                    ns = [r['n'] for r in row_list]
                    min_n, max_n = min(ns), max(ns)
                    n_label = f'n={max_n}' if min_n == max_n else f'n={min_n}–{max_n}'
                    has_sel = _selector_for(root, fam, rid) is not None
                    tabs = ['overview'] + (['layers'] if has_sel else []) + ['doctor', 'compare']
                    reports.append({
                        'report_id': rid,
                        'run_id': vdoc['run_id'],
                        'file': f'platform/{rep_file.parents[1].name}/report/report.json',
                        'kind': 'closed_loop',
                        'title': f'{bench_name}（{n_label} · {len(row_list)} 配置）',
                        'group': model_name,
                        'available_tabs': tabs,
                        'model': model_name,
                        'model_family': fam,
                        'benchmark': bench_name,
                        'task_set': ts,
                        'n_entries': len(row_list),
                        'min_n': min_n,
                        'max_n': max_n,
                        'has_selector': has_sel,
                        'is_primary': True,
                        'superseded_by': None,
                        'date': mtime,
                    })

    # Mark older smaller-n reports for the same (model, benchmark) as superseded
    best_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for r in reports:
        key = (r['model'], r['benchmark'])
        prev = best_by_pair.get(key)
        if prev is None or (r['max_n'], r['date'], r['n_entries']) > (prev['max_n'], prev['date'], prev['n_entries']):
            best_by_pair[key] = r
    for r in reports:
        winner = best_by_pair[(r['model'], r['benchmark'])]
        if winner['report_id'] != r['report_id']:
            r['is_primary'] = False
            r['superseded_by'] = winner['report_id']
            r['title'] += ' [旧版]'

    rep_map = {r['report_id']: r for r in reports}
    for e in entries:
        rm = rep_map.get(e['report_id'])
        if rm:
            e['is_primary'] = rm['is_primary']
            e['superseded_by'] = rm['superseded_by']

    reports.sort(key=lambda r: (not r['is_primary'], r['group'], -r['max_n'], r['benchmark']))
    entries.sort(key=lambda r: (not r['is_primary'], -r['n'], r['benchmark'], r['model'], -r['sr']))

    primary_reps = [r for r in reports if r['is_primary']]
    primary_report_id = max(primary_reps, key=lambda r: (r['max_n'], r['n_entries'], r['date']))['report_id'] if primary_reps else None
    filters = {
        'models': sorted({e['model'] for e in entries}),
        'benchmarks': sorted({e['benchmark'] for e in entries}),
        'hardware': sorted({e['hardware'] for e in entries}),
        'methods': sorted({e['method_id'] for e in entries}),
    }
    return {
        'schema_version': 'leaderboard.v1',
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'primary_report_id': primary_report_id,
        'filters': filters,
        'entries': entries,
        'kernels': kernels,
        'reports': reports,
        'errors': errors,
    }


def filter_leaderboard(
    board: dict[str, Any],
    *,
    model: str | None = None,
    benchmark: str | None = None,
    hardware: str | None = None,
    method: str | None = None,
    max_vram_mib: float | None = None,
    max_latency_ms: float | None = None,
    include_superseded: bool = False,
    risk_limit: float | None = None,
) -> dict[str, Any]:
    lim = risk_limit if (risk_limit is not None and 0.0 < risk_limit < 1.0) else None
    out = []
    for e in board['entries']:
        if not include_superseded and not e.get('is_primary', True):
            continue
        if model and e['model'] != model:
            continue
        if benchmark and e['benchmark'] != benchmark:
            continue
        if hardware and e['hardware'] != hardware:
            continue
        if method and e['method_id'] != method:
            continue
        if max_vram_mib is not None:
            vram = (e.get('kernel') or {}).get('peak_vram_mib') or e.get('peak_vram_mib') or e.get('weights_mib')
            if vram is None or vram > max_vram_mib:
                continue
        if max_latency_ms is not None:
            lat = (e.get('kernel') or {}).get('p95_ms') or e.get('query_p50_ms')
            if lat is None or lat > max_latency_ms:
                continue
        if lim is not None and e.get('paired') and not e.get('is_baseline'):
            p = dict(e['paired'])
            valid = p.get('gate', {}).get('status') != 'invalid'
            p['gate'] = risk_gate(p.get('n10'), int(p.get('n11', 0)) + int(p.get('n10', 0)), limit=lim, valid=valid)
            e = {**e, 'paired': p}
        out.append(e)
    return {**board, 'entries': out, 'risk_limit': lim or 0.05}


def build_report(report_id: str, results_dir: str | Path) -> dict[str, Any] | None:
    root = Path(results_dir)
    path = root / f'{report_id}.json'
    data = _safe_load(path) if path.exists() else None
    if data is None and report_id.startswith('run_') and (root / 'platform').is_dir():
        for rep_file in sorted((root / 'platform').glob('*/report/report.json')):
            pdata = _safe_load(rep_file)
            if not pdata:
                continue
            for rid, _, vdoc in _platform_report_to_closed_loop(rep_file.parents[1], pdata):
                if rid == report_id:
                    path = Path(f'{report_id}.json')
                    data = vdoc
                    break
            if data is not None:
                break
    if data is None:
        return None
    kernel_lookup, _ = _load_kernels(root)
    kind = _report_kind(path, data)
    entries = _extract_closed_loop(path, data, kernel_lookup) if kind == 'closed_loop' else []
    raw_model = data.get('model') or data.get('checkpoint') or report_id
    fam = _model_family(raw_model + ' ' + report_id)

    sel_path = _selector_for(root, fam, report_id) if kind == 'closed_loop' else None
    attached_selector = _safe_load(sel_path) if sel_path else None
    k_path = root / f'kernel_bench_{fam}_v1.json'
    attached_kernel = _safe_load(k_path) if (kind == 'closed_loop' and k_path.exists()) else None

    # Strictly bind sample_videos ONLY to the exact n=100 report that generated them
    vid_path = root / 'sample_videos_manifest.json'
    sample_videos = []
    if report_id == 'closed_loop_vla_adapter_long_n100_v1' and vid_path.exists():
        sample_videos = (_safe_load(vid_path) or {}).get('videos') or []

    # Factual paired failure summary (honest when step-level rescue handoff logs weren't run)
    n10_by_method = {
        e['method_label']: e['paired']['n10']
        for e in entries
        if not e['is_baseline'] and e.get('paired') and e['paired'].get('n10', 0) > 0
    }
    rescue_summary = data.get('rescue_summary') or {
        'mode': 'paired_only',
        'total_n10': sum(n10_by_method.values()),
        'n10_by_method': n10_by_method,
        'note': '当前报告已完成逐局配对退化统计（未运行 FP16 逐步接管重放；如需定位具体不可逆步，请对失败回合执行 embodiq rescue）。',
    }

    return {
        'schema_version': 'report.v1',
        'report_id': report_id,
        'kind': kind,
        'entries': entries,
        'raw': data,
        'attached_selector': attached_selector,
        'attached_kernel': attached_kernel,
        'sample_videos': sample_videos,
        'rescue_summary': rescue_summary,
    }
