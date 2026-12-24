"""Single-source Python aggregator for EmbodiQ leaderboard & unified reports."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

DATACENTER_PATTERNS = ('a100', 'a800', 'h100', 'h200', 'h800', 'b200', 'l40', 'v100')

METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    'fp16': {'label': 'FP16 基线', 'family': 'baseline', 'precision': 'FP16 / BF16', 'kernel_id': 'fp16', 'is_baseline': True},
    'fp_fp': {'label': 'FP16 基线', 'family': 'baseline', 'precision': 'FP16 / BF16', 'kernel_id': 'fp16', 'is_baseline': True},
    'rtn_uniform': {'label': 'Uniform RTN W4', 'family': 'rtn', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm'},
    'rtn_isolated_5pct': {'label': 'RTN + 单层选层 (5%)', 'family': 'rtn_mixed', 'precision': 'W4/BF16 (5%)', 'kernel_id': 'rtn_tinygemm'},
    'rtn_fine_5pct': {'label': 'RTN + 交互选层 (5%)', 'family': 'rtn_mixed', 'precision': 'W4/BF16 (5%)', 'kernel_id': 'rtn_tinygemm'},
    'gptq': {'label': 'GPTQ W4 (64行校准)', 'family': 'gptq', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm'},
    'gptq_512': {'label': 'GPTQ W4 (512行校准)', 'family': 'gptq', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm'},
    'awq_512': {'label': 'AWQ W4 (512行校准)', 'family': 'awq', 'precision': 'W4G128', 'kernel_id': 'rtn_tinygemm'},
    'fp8': {'label': 'FP8 E4M3', 'family': 'fp8', 'precision': 'FP8', 'kernel_id': 'fp8_e4m3fn'},
    'smoothquant': {'label': 'SmoothQuant INT8 (未修复)', 'family': 'smoothquant', 'precision': 'W8A8', 'kernel_id': 'smoothquant_int8'},
    'smoothquant_guarded_512': {'label': 'SmoothQuant INT8 (512行防护)', 'family': 'smoothquant', 'precision': 'W8A8', 'kernel_id': 'smoothquant_int8'},
    'smoothquant_fine_5pct': {'label': 'SmoothQuant (未修复) + 选层', 'family': 'smoothquant', 'precision': 'W8/BF16 (5%)', 'kernel_id': 'smoothquant_int8'},
    'q_fp': {'label': '视觉量化 + FP16 语言', 'family': 'ablation', 'precision': 'W4/FP16', 'kernel_id': None},
    'fp_q': {'label': 'FP16 视觉 + 语言量化', 'family': 'ablation', 'precision': 'FP16/W4', 'kernel_id': None},
    'q_q': {'label': '全模块量化 (W4)', 'family': 'ablation', 'precision': 'W4', 'kernel_id': 'rtn_tinygemm'},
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
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d')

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
    if 'long' not in report_id.lower():
        return None
    p = root / f'{fam}_long_selector_v1.json'
    return p if p.exists() else None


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
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d')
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
) -> dict[str, Any]:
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
            vram = (e.get('kernel') or {}).get('peak_vram_mib') or e.get('weights_mib')
            if vram is None or vram > max_vram_mib:
                continue
        if max_latency_ms is not None:
            lat = (e.get('kernel') or {}).get('p95_ms') or e.get('query_p50_ms')
            if lat is None or lat > max_latency_ms:
                continue
        out.append(e)
    return {**board, 'entries': out}


def build_report(report_id: str, results_dir: str | Path) -> dict[str, Any] | None:
    root = Path(results_dir)
    path = root / f'{report_id}.json'
    if not path.exists():
        return None
    data = _safe_load(path)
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
