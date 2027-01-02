"""Single-source Python aggregator for EmbodiQ leaderboard & unified reports."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import re
from pathlib import Path
from typing import Any

from embodiq.benchmarks.registry import BENCHMARK_CATALOG, LIBERO_SUITES, benchmark_id
from embodiq.core.replays import FEATURED_REPORT, replay_manifest
from embodiq.quant.catalog import STANDARD_METHODS

DATACENTER_PATTERNS = ('a100', 'a800', 'h100', 'h200', 'h800', 'b200', 'l40', 'v100')

PERTURBATION_LABELS: dict[str, str] = {
    'Background Textures': '背景纹理变化',
    'Camera Viewpoints': '相机视角偏移',
    'Language Instructions': '语言指令改写',
    'Light Conditions': '光照条件变化',
    'Objects Layout': '物体初始布局',
    'Robot Initial States': '机械臂初态偏移',
}

# Canonical protocols have compact names. Keep historical IDs and their precise
# budgets/notes so that linked reports and selector ablations remain auditable.
SUITE_METHODS = {mid: meta['label'] for mid, meta in STANDARD_METHODS.items()}
METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    **STANDARD_METHODS,
    'fp_fp': {**STANDARD_METHODS['fp16'], 'label': 'FP16 基线', 'short_label': 'FP16 基线'},
    'rtn_uniform': {
        **STANDARD_METHODS['rtn'], 'label': 'Uniform RTN (W4G128)', 'short_label': 'Uniform RTN',
        'protocol_note': '全候选层均匀 4-bit 舍入量化（无需校准）',
    },
    'rtn_isolated_5pct': {
        **STANDARD_METHODS['rtn_mixed'], 'label': 'RTN W4 + 单层敏感度选层 (5% BF16)',
        'short_label': 'RTN · 单层敏感度 5%', 'precision': 'W4 + 5% BF16', 'budget_bf16': 0.05,
        'protocol_note': '按单层孤立量化误差保留 5% 参数为 BF16',
    },
    'rtn_fine_5pct': {
        **STANDARD_METHODS['rtn_mixed'], 'label': 'RTN W4 + 跨层交互选层 (5% BF16)',
        'short_label': 'RTN · 跨层交互 5%', 'precision': 'W4 + 5% BF16', 'budget_bf16': 0.05,
        'protocol_note': '按全量化边际恢复收益与二阶跨层交互修正保留 5% 参数为 BF16',
    },
    'gptq_512': {
        **STANDARD_METHODS['gptq'], 'label': 'GPTQ (W4G128)',
        'protocol_note': '统一 512 帧跨任务二阶误差补偿离线校准',
    },
    'awq_512': {
        **STANDARD_METHODS['awq'], 'label': 'AWQ (W4G128)',
        'protocol_note': '统一 512 帧显著激活通道缩放离线校准',
    },
    'smoothquant_guarded_512': {
        **STANDARD_METHODS['smoothquant'], 'label': 'SmoothQuant (W8A8)',
        'protocol_note': '统一 512 帧校准 · 含极小激活通道截断保护',
    },
    'smoothquant_fine_5pct': {
        **STANDARD_METHODS['smoothquant'], 'label': 'SmoothQuant + 跨层交互选层 (5% BF16)',
        'short_label': 'SmoothQuant · 交互 5%', 'precision': 'W8 + 5% BF16', 'budget_bf16': 0.05,
        'kernel_exact': False, 'protocol_note': '保留 5% 参数为 BF16',
    },
    'q_fp': {
        'label': '视觉量化 + FP16 语言', 'short_label': '视觉 W4 + 语言 FP16', 'family': 'ablation',
        'precision': 'W4/FP16', 'weight_bits': 4, 'calibration_kind': 'none',
        'budget_bf16': None, 'kernel_id': None, 'kernel_exact': False, 'is_baseline': False,
        'category': 'custom', 'method_category': 'custom', 'protocol_note': '模块级消融',
    },
    'fp_q': {
        'label': 'FP16 视觉 + 语言量化', 'short_label': '视觉 FP16 + 语言 W4', 'family': 'ablation',
        'precision': 'FP16/W4', 'weight_bits': 4, 'calibration_kind': 'none',
        'budget_bf16': None, 'kernel_id': None, 'kernel_exact': False, 'is_baseline': False,
        'category': 'custom', 'method_category': 'custom', 'protocol_note': '模块级消融',
    },
    'q_q': {
        'label': '全模块量化 (W4)', 'short_label': '全模块 W4', 'family': 'ablation',
        'precision': 'W4', 'weight_bits': 4, 'calibration_kind': 'none',
        'budget_bf16': 0.0, 'kernel_id': 'rtn_tinygemm', 'kernel_exact': False, 'is_baseline': False,
        'category': 'custom', 'method_category': 'custom', 'protocol_note': '模块级消融',
    },
}

# The original paired view distinguishes the two individual selection studies.
# Only the suite catalog folds these into RTN-Mixed with an ablation link.
CANONICAL_LABELS = {
    'fp16': 'FP16（基线）', 'smoothquant': 'SmoothQuant (W8A8)', 'fp8': 'FP8 (E4M3)',
    'rtn_fine_5pct': 'RTN W4 · 交互选层 5%', 'rtn_isolated_5pct': 'RTN W4 · 单层选层 5%',
    **{k: v for k, v in SUITE_METHODS.items() if k not in ('fp16', 'smoothquant', 'fp8', 'awq', 'rtn', 'gptq')},
    'awq': 'AWQ (W4G128)', 'rtn': 'RTN', 'rtn_uniform': 'RTN (W4G128)', 'gptq': 'GPTQ (W4G128)',
}
METHOD_ALIASES = {
    'fp_fp': 'fp16', 'smoothquant_guarded_512': 'smoothquant',
    'awq_512': 'awq', 'gptq_512': 'gptq',
}
MODEL_NAMES = MODEL_DISPLAY_NAMES = {
    'vla_adapter': 'VLA-Adapter',
    'openvla_oft': 'OpenVLA-OFT',
    'openvla': 'OpenVLA-7B',
    'fastwam': 'FastWAM',
    'pi05': 'π0.5',
    'pi0_fast': 'π0-FAST',
    'pi0': 'π0',
    'smolvla': 'SmolVLA',
    'xvla': 'X-VLA',
    'molmoact2': 'MolmoAct2',
    'molmoact': 'MolmoAct',
    'spatialvla': 'SpatialVLA',
    'cogact2': 'CogACT2',
    'cogact': 'CogACT',
    'xiaomi_robotics': 'Xiaomi-Robotics-1',
    'falcon': 'FALCON',
    'evo1': 'Evo-1',
    'groot': 'GR00T-N1.7',
    'wall_x': 'Wall-X',
    'lingbot': 'LingBot-VLA-2',
}
# More specific families precede their parents, including in checkpoint paths.
MODEL_PATTERNS = {
    'openvla_oft': r'openvla(?:_?7b)?_?oft',
    'openvla': r'openvla(?:_?7b)?',
    'pi05': r'pi_?0[._]?5',
    'pi0_fast': r'pi_?0_?fast',
    'pi0': r'pi_?0',
    'xvla': r'x_?vla',
    'molmoact2': r'molmoact_?2',
    'cogact2': r'cogact_?2',
    'evo1': r'evo_?1',
    'groot': r'gr(?:oo|00)t',
}
BASELINE_REPORTS = {f'baseline_{fam}_libero': fam for fam in ('vla_adapter', 'fastwam', 'openvla')}
BASELINE_FILE = Path('libero_quant_v1/baseline.json')
BUCKETS = ('n11', 'n10', 'n01', 'n00')
LONG_TASKS = (
    'put both the alphabet soup and the tomato sauce in the basket',
    'put both the cream cheese box and the butter in the basket',
    'turn on the stove and put the moka pot on it',
    'put the black bowl in the bottom drawer of the cabinet and close it',
    'put the white mug on the left plate and put the yellow and white mug on the right plate',
    'pick up the book and place it in the back compartment of the caddy',
    'put the white mug on the plate and put the chocolate pudding to the right of the plate',
    'put both the alphabet soup and the cream cheese box in the basket',
    'put both moka pots on the stove',
    'put the yellow and white mug in the microwave and close it',
)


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


@lru_cache(maxsize=512)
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


def exact_mcnemar_p(n10: int, n01: int) -> float:
    disc = n10 + n01
    if disc <= 0:
        return 1.0
    lo = min(n10, n01)
    tail = _binom_cdf(lo, disc, 0.5)
    return round(min(1.0, 2.0 * tail), 5)


def paired_delta_ci95(n10: int, n01: int, n: int) -> list[float] | None:
    if n <= 0:
        return None
    delta = (n01 - n10) / n
    var = max(0.0, ((n01 + n10) - (n01 - n10) ** 2 / n)) / (n * n)
    half = 1.959963984540054 * math.sqrt(var)
    return [round(max(-1.0, delta - half), 4), round(min(1.0, delta + half), 4)]


def risk_gate(n10: int | None, n_fp_ok: int, limit: float = 0.05, valid: bool = True) -> dict[str, Any]:
    """Compare the measured rate with the limit. The confidence bound is descriptive."""
    gate = {'crr': None, 'ucb95': None, 'n_fp_ok': n_fp_ok, 'limit': limit}
    if not valid:
        return {**gate, 'status': 'invalid', 'label': '未配对', 'tip': '缺少有效的同初态逐局配对记录'}
    if n10 is None or n_fp_ok <= 0:
        return {**gate, 'status': 'insufficient', 'label': '基线 0 胜局', 'tip': 'FP16 基线无成功局，无法计算退化率'}
    crr = n10 / n_fp_ok
    ucb = clopper_pearson_ucb95(n10, n_fp_ok)
    failed = crr > limit
    comparison = '，超出' if failed else ' ≤'
    return {
        **gate, 'status': 'fail' if failed else 'pass', 'crr': crr, 'ucb95': ucb,
        'label': f'退化超 {limit:.0%}' if failed else '通过',
        'tip': f'退化 {n10}/{n_fp_ok} ({crr:.1%}){comparison} {limit:.0%} 上限（95% 单侧上界 {ucb:.1%}）',
    }


def _gates_by_limit(n10: int | None, n_fp_ok: int, valid: bool = True) -> dict[str, dict[str, Any]]:
    return {
        f'{lim:.2f}': risk_gate(n10, n_fp_ok, limit=lim, valid=valid)
        for lim in (0.02, 0.05, 0.10)
    }


def _paired_stats(n11: int, n10: int, n01: int, n00: int, *, baseline=False, valid=True) -> dict[str, Any]:
    n = n11 + n10 + n01 + n00
    if baseline:
        gates = {f'{limit:.2f}': {'status': 'baseline', 'crr': 0.0, 'ucb95': 0.0, 'n_fp_ok': n11, 'limit': limit}
                 for limit in (0.02, 0.05, 0.10)}
    else:
        gates = _gates_by_limit(n10, n11 + n10, valid)
    return {
        'n': n, 'n11': n11, 'n10': n10, 'n01': n01, 'n00': n00,
        'delta_sr': round((n01 - n10) / n, 4) if n else None,
        'delta_ci95': paired_delta_ci95(n10, n01, n), 'p_value': exact_mcnemar_p(n10, n01),
        'gate': gates['0.05'], 'gates_by_limit': gates, 'n10_tasks': [],
    }


def _model_family(name: str) -> str:
    low = name.lower().replace('-', '_').replace('π', 'pi')
    for family in MODEL_NAMES:
        pattern = MODEL_PATTERNS.get(family, family.replace('_', '_?'))
        if re.search(rf'(?<![a-z0-9]){pattern}(?![a-z0-9])', low):
            return family
    return Path(name).name.lower().split()[0] if name else 'unknown'


def _clean_model(name: str, family: str | None = None) -> str:
    return MODEL_NAMES.get(family or _model_family(name), Path(name).name)


def _clean_benchmark(raw_bench: str | None, suite: str | None) -> tuple[str, str]:
    # A native Plus run still names its underlying task suite "libero_10".
    raw_id, suite_id = benchmark_id(raw_bench), benchmark_id(suite)
    key = raw_id if raw_id and raw_id != 'libero' else suite_id or raw_id
    if key and key != 'libero':
        return BENCHMARK_CATALOG[key].label, suite or key
    bench = (raw_bench or '').lower().replace('-', '_')
    ts = (suite or '').lower().replace('-', '_')
    for name, label in LIBERO_SUITES.items():
        if ts in (name, label.lower(), 'libero_' + label.lower()) or bench in (name, 'libero_' + label.lower()):
            return 'LIBERO-' + label, suite or name
    if bench == 'libero' or ts == 'libero':
        return 'LIBERO-Long', suite or 'libero_10'
    return raw_bench or suite or 'Unknown', suite or raw_bench or 'default'


def _report_benchmark(path, data):
    raw = data.get('benchmark')
    if isinstance(raw, dict):
        raw = raw.get('name')
    suite = data.get('task_suite') or data.get('suite')
    if not raw and not benchmark_id(suite) and path.stem.startswith('closed_loop_'):
        # Some external runners encode only the benchmark in the filename.
        parts = path.stem.split('_')[2:]
        for index in range(len(parts)):
            suffix = '_'.join(parts[index:])
            tid = benchmark_id(suffix)
            if tid:
                raw = tid
                if not suite:
                    hints = LIBERO_SUITES if tid == 'libero' else BENCHMARK_CATALOG[tid].template_hint.split(' / ')
                    suite = next((h for h in hints if h and suffix.lower().startswith(h)), None)
                break
    return _clean_benchmark(raw, suite)


def _dimension_key(tab_id, value):
    """Accept template keys, readable labels or prefixed suite names."""
    def token(text):
        return re.sub(r'[\W_]+', '', str(text).lower())

    spec = BENCHMARK_CATALOG[tab_id]
    name = token(value)
    for key, label in spec.columns.items():
        if name in (token(key), token(label), token(tab_id + '_' + key), token(tab_id + '_' + label)):
            return key
    return None


def _dimension_scores(entry, tab_id):
    """Dimension breakdowns are descriptive. They need not partition the paired sample."""
    scores = {}
    for raw in (entry.get('by_category'), entry.get('suite_scores'), entry.get('perturbation_rates')):
        if not isinstance(raw, dict):
            continue
        for name, value in raw.items():
            key = _dimension_key(tab_id, name)
            cell = dict(value) if isinstance(value, dict) else {'sr': value}
            sr = cell.get('sr', cell.get('success_rate'))
            if key and type(sr) in (int, float) and 0 <= sr <= 1:
                scores[key] = {**cell, 'sr': sr}
    return scores


def _method_meta(method_id: str, raw_label: str | None = None) -> dict[str, Any]:
    meta = METHOD_REGISTRY.get(method_id)
    if meta:
        return dict(meta)
    low = (raw_label or method_id).lower()
    w_bits = 16 if any(t in low for t in ('fp16', 'bf16')) else (8 if ('fp8' in low or 'w8' in low) else (4 if 'w4' in low else None))
    is_base = method_id in {'fp16', 'bf16', 'fp32', 'baseline'}
    return {
        'label': raw_label or method_id,
        'short_label': raw_label or method_id,
        'family': method_id.split('_')[0],
        'category': 'baseline' if is_base else 'custom',
        'method_category': 'baseline' if is_base else 'custom',
        'protocol_note': '',
        'precision': 'FP16 / BF16' if is_base else (f'W{w_bits}' if w_bits in {4, 8} else 'custom'),
        'weight_bits': w_bits,
        'calibration_kind': 'none' if (is_base or 'rtn' in low or 'fp8' in low) else 'unknown',
        'budget_bf16': None,
        'kernel_id': None,
        'kernel_exact': False,
        'is_baseline': is_base,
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
        model = _clean_model(ckpt, fam)
        res = data.get('results') or {}
        fp_p50 = (res.get('fp16') or {}).get('p50_ms')
        for kid, item in res.items():
            if not isinstance(item, dict) or item.get('status') not in {None, 'ok'}:
                continue
            p50 = item.get('p50_ms')
            weights_mib = item.get('weights_mib')
            peak_mib = item.get('peak_alloc_mib') or item.get('peak_vram_mib')
            overhead_mib = round(max(0.0, float(peak_mib) - float(weights_mib)), 1) if (peak_mib is not None and weights_mib is not None) else None
            row = {
                'report_id': path.stem,
                'model': model,
                'model_family': fam,
                'kernel_id': kid,
                'label': item.get('label', kid),
                'device': device,
                'hardware_tier': data.get('hardware_tier') or classify_hardware(device),
                'batch_size': data.get('batch_size', 1),
                'warmup': data.get('warmup'),
                'iters': item.get('iters') or data.get('iters'),
                'p50_ms': p50,
                'p95_ms': item.get('p95_ms'),
                'weights_mib': weights_mib,
                'peak_vram_mib': peak_mib,
                'runtime_overhead_mib': overhead_mib,
                'speedup_vs_fp16': round(fp_p50 / p50, 3) if fp_p50 and p50 else None,
            }
            lookup[(fam, kid)] = row
            rows.append(row)
    return lookup, rows


def _extract_closed_loop(path: Path, data: dict[str, Any], kernel_lookup: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    groups = data.get('groups') or data.get('cells')
    if not isinstance(groups, dict) or not groups or data.get('complete') is False:
        return []
    raw_model = data.get('model') or data.get('checkpoint') or path.stem
    fam = _model_family(raw_model + ' ' + path.stem)
    model = _clean_model(raw_model, fam)
    benchmark, task_set = _report_benchmark(path, data)
    raw_device = data.get('device') or data.get('hardware')
    paired_map = data.get('paired_comparisons') if isinstance(data.get('paired_comparisons'), dict) else {}
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d') if path.exists() else datetime.now(timezone.utc).strftime('%Y-%m-%d')

    fp_key = next((k for k in ('fp16', 'fp_fp', 'bf16', 'baseline') if k in groups), None)
    fp_sr = groups[fp_key].get('sr') if fp_key and isinstance(groups[fp_key], dict) else None

    entries: list[dict[str, Any]] = []
    for mid, g in groups.items():
        if not isinstance(g, dict):
            continue
        try:
            n, rate = int(g['n']), float(g['sr'])
            success = int(g['success']) if 'success' in g else round(rate * n)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if n <= 0 or not 0 <= rate <= 1 or not 0 <= success <= n:
            continue
        meta = _method_meta(mid, g.get('label'))
        canonical = METHOD_ALIASES.get(mid, mid)
        sr = round(rate, 4)
        ci = wilson_ci95(success, n)

        pc = paired_map.get(mid) if isinstance(paired_map.get(mid), dict) else None
        if meta.get('is_baseline'):
            paired = _paired_stats(success, 0, 0, n - success, baseline=True)
            val_status = 'VALID'
        elif pc:
            n11, n10, n01, n00 = int(pc.get('n11', 0)), int(pc.get('n10', 0)), int(pc.get('n01', 0)), int(pc.get('n00', 0))
            pc_n = int(pc.get('n', n))
            raw_val = (pc.get('validation') or {}).get('status')
            counts_ok = (min(n11, n10, n01, n00) >= 0 and n11 + n10 + n01 + n00 == pc_n == n
                         and n11 + n01 == success and fp_sr is not None
                         and n11 + n10 == groups[fp_key].get('success', round(float(fp_sr) * n))
                         and groups[fp_key].get('n') == n)
            val_status = raw_val if raw_val else ('VALID' if counts_ok else 'UNVALIDATED')
            if not counts_ok:
                val_status = 'INVALID'
            paired = _paired_stats(n11, n10, n01, n00, valid=val_status != 'INVALID')
            paired['n'] = pc_n
            paired['n10_tasks'] = [t['task_id'] for t in (pc.get('by_task') or []) if t.get('n10', 0) > 0]
            if pc.get('delta_sr') is not None:
                paired['delta_sr'] = round(float(pc['delta_sr']), 4)
            if pc.get('delta_ci95'):
                paired['delta_ci95'] = [round(float(x), 4) for x in pc['delta_ci95']]
            if pc.get('p_value') is not None:
                paired['p_value'] = round(float(pc['p_value']), 5)
        else:
            paired = None
            val_status = 'UNPAIRED'

        kid = meta.get('kernel_id')
        kinfo = kernel_lookup.get((fam, kid)) if kid else None
        kernel_match = ('exact' if meta.get('kernel_exact') else 'reference') if kinfo else 'missing'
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
            'canonical_id': canonical,
            'canonical_label': CANONICAL_LABELS.get(canonical, meta['short_label']),
            'method_label': meta['label'],
            'short_label': meta.get('short_label') or meta['label'],
            'method_family': meta['family'],
            'method_category': meta['method_category'],
            'precision': g.get('precision', meta['precision']),
            'weight_bits': g.get('weight_bits', meta.get('weight_bits')),
            'calibration_kind': g.get('calibration_kind', meta.get('calibration_kind', 'unknown')),
            'budget_bf16': g.get('budget_bf16', meta.get('budget_bf16')),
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
            **({'query_p95_ms': g['query_p95_ms']} if 'query_p95_ms' in g else {}),
            'weights_mib': g.get('weights_mib'),
            'peak_vram_mib': g.get('peak_vram_mib'),
            'by_category': g.get('by_category') or g.get('by_dimension'),
            'suite_scores': g.get('suite_scores') or {},
            'paired': paired,
            'kernel': kinfo,
            'kernel_match': kernel_match,
            'provenance': {
                'file': path.name,
                'source': 'local' if data.get('source') == 'local' or data.get('run_id') else 'report',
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


def _collect_episode_records(
    report_id: str,
    results_dir: Path,
    entries: list[dict[str, Any]],
    sample_videos: list[dict[str, Any]],
    platform_run_dir: Path | None = None,
    platform_model_id: str | None = None,
    platform_suite: str | None = None,
    episode_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Extract canonical per-episode manifest, per-method outcomes, and task/perturbation breakdown."""
    # Anchor initial states and task descriptions to FP16 even when it is listed last.
    method_ids = [e['method_id'] for e in sorted(entries, key=lambda e: not e.get('is_baseline'))]
    if not method_ids:
        return [], {}, []

    fp_id = next((e['method_id'] for e in entries if e.get('is_baseline')), 'fp16')
    vid_map = {}
    for v in sample_videos:
        tid = int(v.get('task_id', -1))
        eidx = int(v.get('episode_idx', -1))
        qm = str(v.get('quant_method') or '').lower()
        if qm not in method_ids and qm in ('rtn', 'rtn_uniform', 'uniform rtn w4'):
            qm = next((m for m in ('rtn_uniform', 'rtn') if m in method_ids), '')
        if v.get('fp16_video'):
            vid_map[fp_id, tid, eidx] = v['fp16_video']
        if qm in method_ids and v.get('quant_video'):
            vid_map[qm, tid, eidx] = v['quant_video']

    manifest_map: dict[str, dict[str, Any]] = {}
    method_outcomes: dict[str, dict[str, dict[str, Any]]] = {}

    embedded: dict[str, dict[int, dict[str, Any]]] = {}
    for row in episode_rows or []:
        tid = row['task_id']
        doc = embedded.setdefault(row['method'], {}).setdefault(tid, {
            'task_id': tid, 'task_suite': entries[0]['task_set'],
            'task_description': row.get('task_description', f'任务 {tid}'), 'episodes': [],
        })
        doc['episodes'].append({
            'episode_idx': row['episode_idx'], 'success': row['success'],
            'steps': row.get('steps'), 'status': row.get('status'),
            'aux': {'initial_state_sha256': row['init_sha'], 'liberoplus': {'category': row.get('category')}},
        })

    for mid in method_ids:
        if embedded:
            docs = embedded.get(mid, {}).values()
        elif platform_run_dir is not None and platform_model_id and platform_suite:
            mdir = platform_run_dir / 'results' / mid / platform_model_id / platform_suite
            docs = map(_safe_load, sorted(mdir.rglob('*_task*_results.json')))
        else:
            rdir = results_dir / report_id / mid
            docs = map(_safe_load, sorted(rdir.rglob('*_task*_results.json')))
        out_for_method: dict[str, dict[str, Any]] = {}
        for doc in docs:
            if not doc or not isinstance(doc.get('episodes'), list):
                continue
            suite = str(doc.get('task_suite') or platform_suite or entries[0].get('task_set') or 'libero_10')
            tid = int(doc.get('task_id', 0))
            tdesc = str(doc.get('task_description') or f'Task {tid}')
            for ep in doc['episodes']:
                if not isinstance(ep, dict):
                    continue
                eidx = int(ep.get('episode_idx', 0))
                sid = f'{suite}:t{tid}:e{eidx}'
                aux = ep.get('aux') if isinstance(ep.get('aux'), dict) else {}
                lp = aux.get('liberoplus') if isinstance(aux.get('liberoplus'), dict) else {}
                cat = lp.get('category') or ep.get('category') or aux.get('category') or doc.get('category')
                init_sha = str(aux.get('initial_state_sha256') or '')
                if sid in manifest_map:
                    ref = manifest_map[sid]
                    if (init_sha and ref['init_sha'] not in (None, init_sha)) or ref['category'] != cat:
                        # Never pair different states or perturbations under a common episode index.
                        continue
                    if init_sha and not ref['init_sha']:
                        ref['init_sha'] = init_sha
                if sid not in manifest_map:
                    manifest_map[sid] = {
                        'sample_id': sid,
                        'suite': suite,
                        'task_id': tid,
                        'episode_idx': eidx,
                        'task_description': tdesc,
                        'category': cat,
                        'category_label': PERTURBATION_LABELS.get(cat, cat) if cat else None,
                        'base_task_id': lp.get('base_task_id'),
                        'difficulty': lp.get('difficulty'),
                        'init_sha': init_sha or None,
                    }
                status = str(ep.get('status') or ('success' if ep.get('success') else 'timeout'))
                ok = status == 'success' or bool(ep.get('success'))
                rec: dict[str, Any] = {
                    'ok': ok,
                    'status': status,
                    'steps': ep.get('env_steps') if ep.get('env_steps') is not None else ep.get('steps'),
                }
                if (mid, tid, eidx) in vid_map:
                    rec['video'] = vid_map[mid, tid, eidx]
                out_for_method[sid] = rec
        if out_for_method:
            method_outcomes[mid] = out_for_method

    if not manifest_map:
        return [], {}, []

    has_categories = any(m.get('category') for m in manifest_map.values())
    if has_categories:
        manifest = sorted(
            manifest_map.values(),
            key=lambda m: (str(m.get('category') or ''), int(m.get('base_task_id') or 0), int(m['task_id']), int(m['episode_idx'])),
        )
    else:
        manifest = sorted(
            manifest_map.values(),
            key=lambda m: (int(m['task_id']), int(m['episode_idx'])),
        )

    # Assign stable within-row slot index for clean matrix rendering (e.g. 10x10 or 6x12 or 10x4)
    row_slots: dict[str, int] = {}
    for item in manifest:
        rkey = str(item['category']) if has_categories and item.get('category') else f"task_{item['task_id']}"
        slot = row_slots.get(rkey, 0)
        item['row_key'] = rkey
        item['slot_idx'] = slot
        row_slots[rkey] = slot + 1

    # Build per-row vulnerability breakdown across all methods
    fp_out = method_outcomes.get(fp_id, {})
    groups_order: list[str] = []
    by_row_samples: dict[str, list[dict[str, Any]]] = {}
    for item in manifest:
        rk = item['row_key']
        if rk not in by_row_samples:
            groups_order.append(rk)
            by_row_samples[rk] = []
        by_row_samples[rk].append(item)

    breakdown: list[dict[str, Any]] = []
    for rk in groups_order:
        slist = by_row_samples[rk]
        s0 = slist[0]
        label = (s0.get('category_label') or s0.get('category')) if has_categories else f"任务 {s0['task_id']}"
        subtitle = s0.get('category') if has_categories else s0.get('task_description', '')
        fp_succ = sum(1 for s in slist if fp_out.get(s['sample_id'], {}).get('ok'))
        fp_n = sum(1 for s in slist if s['sample_id'] in fp_out)
        fp_sr = round(fp_succ / fp_n, 4) if fp_n else None
        per_method: dict[str, dict[str, Any]] = {}
        worst_delta = 0.0
        for mid, mout in method_outcomes.items():
            n_m = 0
            succ_m = 0
            n11 = n10 = n01 = n00 = 0
            n10_sids: list[str] = []
            for s in slist:
                sid = s['sample_id']
                if sid not in mout:
                    continue
                n_m += 1
                b_ok = bool(mout[sid]['ok'])
                if b_ok:
                    succ_m += 1
                if sid in fp_out:
                    a_ok = bool(fp_out[sid]['ok'])
                    if a_ok and b_ok:
                        n11 += 1
                    elif a_ok and not b_ok:
                        n10 += 1
                        n10_sids.append(sid)
                    elif not a_ok and b_ok:
                        n01 += 1
                    else:
                        n00 += 1
            sr_m = round(succ_m / n_m, 4) if n_m else None
            delta_m = round(sr_m - fp_sr, 4) if (sr_m is not None and fp_sr is not None) else None
            if mid != fp_id and delta_m is not None and delta_m < worst_delta:
                worst_delta = delta_m
            per_method[mid] = {
                'n': n_m,
                'success': succ_m,
                'sr': sr_m,
                'delta_sr': delta_m,
                'n11': n11,
                'n10': n10,
                'n01': n01,
                'n00': n00,
                'n10_sample_ids': n10_sids,
            }
        breakdown.append({
            'row_key': rk,
            'group_by': 'perturbation' if has_categories else 'task',
            'task_id': None if has_categories else s0['task_id'],
            'label': label,
            'subtitle': subtitle,
            'n': len(slist),
            'fp_ok': fp_succ,
            'fp_sr': fp_sr,
            'worst_delta': worst_delta,
            'methods': per_method,
        })

    if has_categories:
        for entry in entries:
            rates = {}
            for row in breakdown:
                stats = row['methods'].get(entry['method_id'])
                if stats and stats['n']:
                    rates[row['row_key']] = {
                        'label': row['label'], 'n': stats['n'], 'success': stats['success'],
                        'sr': stats['sr'], 'n10': stats['n10'], 'fp_ok': stats['n11'] + stats['n10'],
                    }
            entry['perturbation_rates'] = rates

    return manifest, method_outcomes, breakdown


def compare_report_methods(report: dict[str, Any], method_a: str, method_b: str, risk_limit: float = 0.05) -> dict[str, Any]:
    """Exact sample-aligned 4-bucket Head-to-Head comparison between ANY two methods in a report."""
    manifest = report.get('episodes_manifest') or []
    outcomes = report.get('method_outcomes') or {}
    entries_by_id = {e['method_id']: e for e in (report.get('entries') or [])}
    paired = entries_by_id.get(method_b, {}).get('paired') or {}
    valid = paired.get('gate', {}).get('status') != 'invalid'

    if method_a == method_b:
        return {'status': 'INVALID', 'error': '请选择两个不同的方案进行逐局对照', 'a': method_a, 'b': method_b}

    out_a = outcomes.get(method_a)
    out_b = outcomes.get(method_b)
    if out_a and out_b and manifest:
        buckets: dict[str, list[str]] = {'n11': [], 'n10': [], 'n01': [], 'n00': []}
        missing_a: list[str] = []
        missing_b: list[str] = []
        for item in manifest:
            sid = item['sample_id']
            ra, rb = out_a.get(sid), out_b.get(sid)
            if ra is None:
                missing_a.append(sid)
                continue
            if rb is None:
                missing_b.append(sid)
                continue
            a_ok, b_ok = bool(ra['ok']), bool(rb['ok'])
            if a_ok and b_ok:
                buckets['n11'].append(sid)
            elif a_ok and not b_ok:
                buckets['n10'].append(sid)
            elif not a_ok and b_ok:
                buckets['n01'].append(sid)
            else:
                buckets['n00'].append(sid)
        n11, n10, n01, n00 = len(buckets['n11']), len(buckets['n10']), len(buckets['n01']), len(buckets['n00'])
        n = n11 + n10 + n01 + n00
        delta = round((n01 - n10) / n, 4) if n else None
        a_is_base = bool((entries_by_id.get(method_a) or {}).get('is_baseline'))
        return {
            'status': 'VALID' if (n > 0 and not missing_a and not missing_b) else ('PARTIAL' if n > 0 else 'UNPAIRED'),
            'exact_episodes': True,
            'a': method_a,
            'b': method_b,
            'a_label': (entries_by_id.get(method_a) or {}).get('short_label', method_a),
            'b_label': (entries_by_id.get(method_b) or {}).get('short_label', method_b),
            'expected_n': len(manifest),
            'n': n,
            'n11': n11,
            'n10': n10,
            'n01': n01,
            'n00': n00,
            'a_ok': n11 + n10,
            'b_ok': n11 + n01,
            'loss_rate_vs_a': round(n10 / (n11 + n10), 4) if (n11 + n10) > 0 else None,
            'delta_sr': delta,
            'delta_ci95': paired_delta_ci95(n10, n01, n),
            'p_value': exact_mcnemar_p(n10, n01),
            'gate_vs_fp16': risk_gate(n10, n11 + n10, limit=risk_limit, valid=valid) if a_is_base else None,
            'buckets': buckets,
            'missing_a': missing_a,
            'missing_b': missing_b,
        }

    # Fallback ONLY when one side is the report's baseline and summary paired counts exist
    ea, eb = entries_by_id.get(method_a), entries_by_id.get(method_b)
    if ea and eb and ea.get('is_baseline') and eb.get('paired'):
        p = eb['paired']
        n11, n10, n01, n00 = int(p['n11']), int(p['n10']), int(p['n01']), int(p['n00'])
        n = int(p['n'])
        return {
            'status': 'SUMMARY_ONLY',
            'exact_episodes': False,
            'a': method_a,
            'b': method_b,
            'a_label': ea.get('short_label', method_a),
            'b_label': eb.get('short_label', method_b),
            'expected_n': n,
            'n': n,
            'n11': n11, 'n10': n10, 'n01': n01, 'n00': n00,
            'a_ok': n11 + n10, 'b_ok': n11 + n01,
            'loss_rate_vs_a': round(n10 / (n11 + n10), 4) if (n11 + n10) > 0 else None,
            'delta_sr': p.get('delta_sr'),
            'delta_ci95': p.get('delta_ci95'),
            'p_value': p.get('p_value'),
            'gate_vs_fp16': risk_gate(n10, n11 + n10, limit=risk_limit, valid=valid),
            'buckets': {'n11': [], 'n10': [], 'n01': [], 'n00': []},
            'missing_a': [], 'missing_b': [],
        }
    if ea and eb and eb.get('is_baseline') and ea.get('paired'):
        p = ea['paired']
        n11, n10, n01, n00 = int(p['n11']), int(p['n01']), int(p['n10']), int(p['n00'])
        n = int(p['n'])
        ci = p.get('delta_ci95')
        return {
            'status': 'SUMMARY_ONLY',
            'exact_episodes': False,
            'a': method_a,
            'b': method_b,
            'a_label': ea.get('short_label', method_a),
            'b_label': eb.get('short_label', method_b),
            'expected_n': n,
            'n': n,
            'n11': n11, 'n10': n10, 'n01': n01, 'n00': n00,
            'a_ok': n11 + n10, 'b_ok': n11 + n01,
            'loss_rate_vs_a': round(n10 / (n11 + n10), 4) if (n11 + n10) > 0 else None,
            'delta_sr': round(-float(p['delta_sr']), 4) if p.get('delta_sr') is not None else None,
            'delta_ci95': [round(-ci[1], 4), round(-ci[0], 4)] if ci else None,
            'p_value': p.get('p_value'),
            'gate_vs_fp16': None,
            'buckets': {'n11': [], 'n10': [], 'n01': [], 'n00': []},
            'missing_a': [], 'missing_b': [],
        }
    return {
        'status': 'UNAVAILABLE',
        'exact_episodes': False,
        'error': '该报告仅包含相对 FP16 的汇总计数，未提供逐局日志，无法反推任意两个量化方案之间的逐局交集。',
        'a': method_a,
        'b': method_b,
    }


def _platform_report_to_closed_loop(run_dir: Path, doc: dict[str, Any]) -> list[tuple[str, Path, dict[str, Any], str, str]]:
    """Convert a completed `embodiq/pipeline-report/1` run into standard `closed_loop_v1` virtual documents."""
    if doc.get('schema') != 'embodiq/pipeline-report/1' or not doc.get('complete'):
        return []
    cells = doc.get('cells')
    if not isinstance(cells, list) or not cells:
        return []
    try:
        from embodiq.core.compare import compare_runs
    except ModuleNotFoundError as exc:
        if exc.name != 'embodiq.core.compare':
            raise
        compare_runs = None  # Standalone snapshot without the pipeline package.
    by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for c in cells:
        if not isinstance(c, dict) or not c.get('model') or not c.get('method') or not c.get('n_episodes'):
            continue
        suite = c.get('suite') or c.get('task_suite')
        if not suite or (c.get('n_success') is None and c.get('success_rate') is None):
            continue
        bench = c.get('benchmark') or doc.get('benchmark')
        if isinstance(bench, dict):
            bench = bench.get('name')
        bench, _ = _clean_benchmark(bench or benchmark_id(suite) or 'libero', suite)
        by_pair.setdefault((str(c['model']), str(suite), bench), []).append(c)
    out: list[tuple[str, Path, dict[str, Any], str, str]] = []
    run_id = str(doc.get('run_id') or run_dir.name)
    for (model_id, suite, bench), rows in sorted(by_pair.items()):
        groups: dict[str, Any] = {}
        paired: dict[str, Any] = {}
        fp_dir = run_dir / 'results' / 'fp16' / model_id
        for c in rows:
            mid = str(c['method'])
            n = int(c['n_episodes'])
            succ = int(c['n_success']) if c.get('n_success') is not None else round(float(c.get('success_rate') or 0) * n)
            sr = float(c['success_rate']) if c.get('success_rate') is not None else (succ / n if n else 0.0)
            nvml_gib = c.get('steady_nvml_gib') or c.get('steady_alloc_gib')
            groups[mid] = {
                'n': n,
                'success': succ,
                'sr': sr,
                'query_p50_ms': round(float(c['query_ms']), 2) if c.get('query_ms') is not None else None,
                'query_p95_ms': c.get('query_p95_ms'),
                'peak_vram_mib': round(float(nvml_gib) * 1024.0, 1) if nvml_gib is not None else None,
            }
            for key in ('by_category', 'by_dimension', 'suite_scores', 'precision', 'weight_bits',
                        'budget_bf16', 'calibration_kind', 'label', 'weights_mib'):
                if c.get(key) is not None:
                    groups[mid][key] = c[key]
            if mid != 'fp16' and isinstance(c.get('paired'), dict):
                paired[mid] = c['paired']
            var_dir = run_dir / 'results' / mid / model_id
            if compare_runs and mid != 'fp16' and (fp_dir / suite).is_dir() and (var_dir / suite).is_dir():
                try:
                    paired[mid] = compare_runs(fp_dir / suite, var_dir / suite)
                except Exception:
                    pass
        rid = f'run_{run_id}_{model_id}_{suite}' if len(by_pair) > 1 else f'run_{run_id}'
        if sum(1 for m, s, _ in by_pair if (m, s) == (model_id, suite)) > 1:
            rid += '_' + (benchmark_id(bench) or re.sub(r'[^a-zA-Z0-9]+', '_', bench))
        if compare_runs is None and 'fp16' in groups:
            methods = [{'method_id': mid, 'is_baseline': mid == 'fp16'} for mid in groups]
            manifest, outcomes, _ = _collect_episode_records(rid, run_dir, methods, [], run_dir, model_id, suite)
            report = {'episodes_manifest': manifest, 'method_outcomes': outcomes, 'entries': methods}
            for mid in groups.keys() - {'fp16'}:
                cmp = compare_report_methods(report, 'fp16', mid)
                if cmp['status'] == 'VALID' and cmp['n'] == groups[mid]['n']:
                    paired[mid] = {key: cmp[key] for key in ('n', 'n11', 'n10', 'n01', 'n00', 'delta_sr', 'delta_ci95', 'p_value')}
        virtual = {
            'schema': 'closed_loop_v1',
            'status': 'completed',
            'run_id': run_id,
            'model': model_id,
            'benchmark': bench,
            'task_suite': suite,
            'device': rows[0].get('device') or doc.get('device'),
            'seed': doc.get('seed'),
            'groups': groups,
            'paired_comparisons': paired,
        }
        out.append((rid, run_dir / 'report' / 'report.json', virtual, model_id, suite))
    return out


def _benchmark_views(contexts: list[dict[str, Any]], entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Index only primary reports. Missing matrix cells represent unmeasured combinations."""
    by_benchmark: dict[str, list[dict[str, Any]]] = {}
    models = list(dict.fromkeys(c['model'] for c in contexts))
    reports: dict[str, dict[str, dict[str, Any]]] = {}
    labels = {}
    totals: dict[str, int] = {}
    for c in contexts:
        by_benchmark.setdefault(c['benchmark'], []).append(c)
    for e in entries:
        if not e['is_primary']:
            continue
        # The historical paired matrix uses rtn_uniform as the comparison
        # key. Keep that ID local to the view, without rewriting native RTN.
        key = 'rtn_uniform' if e['canonical_id'] == 'rtn' else e['canonical_id']
        labels.setdefault(key, CANONICAL_LABELS.get(key, e['canonical_label']))
        methods = reports.setdefault(e['report_id'], {})
        # Prefer the standardized 512-frame variant when a legacy alias also exists.
        if key not in methods or e['method_id'].endswith('_512'):
            methods[key] = e
        totals[e['benchmark']] = totals.get(e['benchmark'], 0) + e['n']

    order = {key: i for i, key in enumerate(CANONICAL_LABELS)}
    methods = sorted(labels, key=lambda key: (order.get(key, len(order)), key))
    benchmarks, matrix, shifts = [], [], []
    priority = {'LIBERO-Long': 0, 'LIBERO-Plus': 1}
    fields = ('model', 'model_family', 'report_id', 'n', 'fp_ok', 'n_methods', 'date', 'hardware', 'hardware_tier', 'seed')
    for name in sorted(by_benchmark, key=lambda b: (priority.get(b, 2), b)):
        group = by_benchmark[name]
        bid = re.sub(r'[^\w]+', '_', name.lower()).strip('_')
        tid = benchmark_id(name)
        if tid and tid != 'libero':
            bid = tid
        perturbed = group[0]['group_by'] == 'perturbation'
        samples = group[0]['n']
        categories = max((len(e.get('perturbation_rates', {}))
                          for e in reports[group[0]['report_id']].values()), default=0)
        subtitle = f'{samples} 局'
        if name == 'LIBERO-Long':
            subtitle = '10 个长程任务'
        elif perturbed and categories:
            subtitle = f'{categories} 类环境扰动 · {samples} 局'
        elif tid:
            subtitle = BENCHMARK_CATALOG[tid].subtitle
        benchmarks.append({
            'benchmark_id': bid, 'benchmark': name, 'is_perturbed': perturbed, 'subtitle': subtitle,
            'models': [{k: c[k] for k in fields} for c in group], 'total_paired_runs': totals[name],
        })
        rows = []
        for key in methods:
            cells = {}
            for c in group:
                entry = reports[c['report_id']].get(key)
                if entry:
                    cells[c['model']] = {k: entry[k] for k in ('id', 'report_id', 'method_id', 'sr', 'n')}
            rows.append({'canonical_id': key, 'label': labels[key], 'cells': cells,
                         'method_category': _method_meta(key)['method_category']})
        matrix.append({'benchmark_id': bid, 'benchmark': name, 'models': models, 'rows': rows})

    plus = {c['model']: c for c in by_benchmark.get('LIBERO-Plus', [])}
    for c in by_benchmark.get('LIBERO-Long', []):
        other = plus.get(c['model'])
        if not other:
            continue
        clean, perturbed = reports[c['report_id']], reports[other['report_id']]
        rows = []
        for key in methods:
            if key not in clean or key not in perturbed:
                continue
            a, b = clean[key], perturbed[key]
            rows.append({
                'canonical_id': key, 'label': labels[key], 'is_baseline': a['is_baseline'],
                'method_category': a['method_category'],
                'clean_sr': a['sr'], 'perturbed_sr': b['sr'], 'drop_pp': round(100 * (a['sr'] - b['sr']), 2),
                'clean_n10': (a['paired'] or {}).get('n10'), 'clean_fp_ok': c['fp_ok'],
                'perturbed_n10': (b['paired'] or {}).get('n10'), 'perturbed_fp_ok': other['fp_ok'],
                'clean_method_id': a['method_id'], 'perturbed_method_id': b['method_id'],
            })
        shifts.append({'model': c['model'], 'model_family': c['model_family'], 'clean_report_id': c['report_id'],
                       'perturbed_report_id': other['report_id'], 'rows': rows})
    return {
        'benchmarks': benchmarks, 'cross_model_matrix': matrix, 'clean_to_perturbed': shifts,
        'scale_summary': {'n_models': len(models), 'n_benchmarks': len(benchmarks),
                          'n_methods': len(methods), 'total_paired_episodes': sum(totals.values())},
    }


def _canonical(entry):
    key = entry['canonical_id']
    return {'rtn_uniform': 'rtn', 'rtn_fine_5pct': 'rtn_mixed'}.get(key, key)


def _selector_pair(entries):
    by_id = {e['method_id']: e for e in entries}
    pair = {}
    for name, mid in [('isolated', 'rtn_isolated_5pct'), ('fine', 'rtn_fine_5pct')]:
        if mid not in by_id:
            return None
        e = by_id[mid]
        paired = e['paired'] or {}
        pair[name] = {'method_id': mid, 'sr': e['sr'], 'n': e['n'],
                      'n10': paired.get('n10'), 'n01': paired.get('n01')}
    return pair


def _combined_stats(scores, baseline):
    return _paired_stats(*(sum(s[k] for s in scores) for k in BUCKETS), baseline=baseline,
                         valid=all(s['gate']['status'] != 'invalid' for s in scores))


def _baseline_report(doc, report_id, *, episodes=True):
    """Compute paired suite and pooled counts from full state keys. Only Long needs a UI manifest."""
    family = BASELINE_REPORTS[report_id]
    rows = {r['method']: r for r in doc.get('rows', []) if r['model'] == family}
    if 'fp16' not in rows:
        return None
    efficiency = doc['efficiency']
    device = efficiency['hardware']['gpu']
    resources = {r['method']: r for r in efficiency['rows'] if r['model'] == family}
    scores, groups, comparisons, outcomes = {}, {}, {}, {}
    manifest, breakdown = [], []
    for suite, label in LIBERO_SUITES.items():
        reference = rows['fp16']['suites'][suite]['episodes']
        fp = {(t, i, sha): ok for t, i, ok, _, sha in reference}
        fp_ok = sum(fp.values())
        methods = {}
        long = episodes and suite == 'libero_10'
        if long:
            for t, i, sha in sorted(fp):
                manifest.append({
                    'sample_id': f'{suite}:t{t}:e{i}', 'suite': suite, 'task_id': t, 'episode_idx': i,
                    'row_key': f'task_{t}', 'slot_idx': i, 'init_sha': sha, 'category': None,
                    'task_description': LONG_TASKS[t] if t < len(LONG_TASKS) else f'Task {t}',
                })
        for mid, row in rows.items():
            records = row['suites'][suite]['episodes']
            actual = {(t, i, sha): (ok, steps) for t, i, ok, steps, sha in records}
            valid = (len(actual) == len(records) == len(fp) == len(reference) and actual.keys() == fp.keys())
            counts = dict.fromkeys(BUCKETS, 0)
            lost = []
            for key, (ok, steps) in actual.items():
                if key not in fp:
                    continue
                bucket = f'n{int(fp[key])}{int(ok)}'
                counts[bucket] += 1
                if long:
                    sid = f'{suite}:t{key[0]}:e{key[1]}'
                    outcomes.setdefault(mid, {})[sid] = {
                        'ok': ok, 'steps': steps, 'status': 'success' if ok else 'timeout',
                    }
                    if bucket == 'n10':
                        lost.append(sid)
            n, success = len(records), sum(r[2] for r in records)
            stats = _paired_stats(**counts, baseline=mid == 'fp16', valid=valid)
            score = {**stats, 'n': n, 'success': success, 'sr': success / n, 'fp_ok': fp_ok}
            scores.setdefault(mid, {})[suite] = score
            methods[mid] = {**score, 'n10_sample_ids': lost}
        breakdown.append({
            'row_key': suite, 'group_by': 'suite', 'label': f'LIBERO-{label} ({len(fp)} 局)',
            'subtitle': '', 'n': len(fp), 'fp_ok': fp_ok, 'fp_sr': fp_ok / len(fp),
            'worst_delta': min(m['delta_sr'] for m in methods.values() if m['delta_sr'] is not None),
            'methods': methods,
        })

    for mid, by_suite in scores.items():
        cells = by_suite.values()
        n, success = sum(s['n'] for s in cells), sum(s['success'] for s in cells)
        res = resources[mid]
        groups[mid] = {
            'n': n, 'success': success, 'sr': success / n, 'query_p50_ms': res['query_ms'],
            'query_p95_ms': res['query_p95_ms'], 'peak_vram_mib': res['steady_nvml_gib'] * 1024,
        }
        if mid != 'fp16':
            stats = _combined_stats(cells, False)
            comparisons[mid] = {k: stats[k] for k in (*BUCKETS, 'n', 'delta_sr', 'delta_ci95', 'p_value')}
            comparisons[mid]['validation'] = {'status': 'INVALID' if stats['gate']['status'] == 'invalid' else 'VALID'}
    raw = {'schema': 'closed_loop_v1', 'model': family, 'benchmark': 'LIBERO 全集 (40 任务)',
           'task_suite': 'libero_all', 'device': device, 'seed': doc.get('seed'), 'protocol': doc.get('protocol'),
           'groups': groups, 'paired_comparisons': comparisons}
    entries = _extract_closed_loop(Path(f'{report_id}.json'), raw, {})
    for e in entries:
        mid = e['method_id']
        e.update(method_label=SUITE_METHODS[mid], short_label=SUITE_METHODS[mid], canonical_id=mid,
                 canonical_label=SUITE_METHODS[mid], suite_scores=scores[mid], avg_sr=e['sr'],
                 efficiency={**resources[mid], 'hardware': device}, latency_p50_ms=e['query_p50_ms'],
                 latency_p95_ms=e['query_p95_ms'], hardware_tier=classify_hardware(device))
        e['provenance'].update(file=f'baselines/{BASELINE_FILE}', date=doc['frozen'][:10], source='baseline')
        if mid == 'rtn_mixed':
            e['budget_bf16'] = float(rows[mid]['variant'])
            e['protocol_note'] = f"按各任务集的训练帧选择敏感层，BF16 参数预算为 {e['budget_bf16']:.0%}。"
    losses = {e['method_label']: e['paired']['n10'] for e in entries if not e['is_baseline']}
    return {
        'schema_version': 'report.v1', 'report_id': report_id, 'kind': 'closed_loop', 'raw': raw,
        'entries': entries, 'task_breakdown': breakdown, 'episodes_manifest': manifest,
        'episodes_suite': 'libero_10', 'method_outcomes': outcomes, 'sample_videos': [],
        'attached_selector': None, 'attached_kernel': None,
        'rescue_summary': {'mode': 'paired_only', 'total_n10': sum(losses.values()), 'n10_by_method': losses,
                           'note': '全 40 任务汇总（每任务 50 种初态，共 2,000 局）。逐局对照展示 LIBERO-Long。'},
    }


def _catalog_row(e, tab_id):
    mid = _canonical(e)
    kernel = e.get('kernel') or {}
    if kernel.get('device') != e['hardware']:
        kernel = {}
    return {
        'row_id': f"{tab_id}:{e['model']}:{mid}", 'model': e['model'], 'model_family': e['model_family'],
        'method_id': mid, 'canonical_id': mid, 'method_label': SUITE_METHODS.get(mid, e['short_label']),
        'method_category': e['method_category'], 'method_family': e['method_family'],
        'precision': METHOD_REGISTRY[mid]['precision'] if mid == 'rtn_mixed' else e['precision'],
        'weight_bits': e['weight_bits'], 'calibration_kind': e['calibration_kind'],
        'budget_bf16': e['budget_bf16'], 'is_baseline': e['is_baseline'], 'primary_sr': e['sr'],
        'primary_n': e['n'], 'primary_label': '总体成功率', 'success': e['success'], 'ci95': e['ci95'],
        'task_set': e['task_set'], 'paired': e['paired'],
        'suite_scores': dict(e['suite_scores']) if e['provenance']['source'] == 'baseline' else {},
        'peak_vram_mib': kernel.get('peak_vram_mib') or e['peak_vram_mib'],
        'latency_p50_ms': kernel.get('p50_ms') or e['query_p50_ms'],
        'latency_p95_ms': kernel.get('p95_ms') or e.get('query_p95_ms'),
        'weights_mib': e['weights_mib'] if e['weights_mib'] is not None else kernel.get('weights_mib'),
        'hardware': e['hardware'], 'hardware_tier': e['provenance']['hardware_tier'],
        'efficiency': e.get('efficiency'), 'kernel_match': e['kernel_match'] if kernel else 'missing',
        'provenance': e['provenance'],
        'detail_report_id': e['report_id'], 'detail_method_id': e['method_id'], 'protocol_note': e['protocol_note'],
    }


def _suite_catalog(root, entries):
    tabs = {
        key: {
            'id': key, 'benchmark_id': key, 'group': spec.group,
            'label': spec.label, 'subtitle': spec.subtitle, 'template_hint': spec.template_hint,
            'columns': [{'key': k, 'label': v} for k, v in spec.columns.items()],
            'rows': [], 'total_paired_episodes': 0,
        }
        for key, spec in BENCHMARK_CATALOG.items()
    }
    # A single report shares one set of initial states across its methods. A
    # multi-report tab instead shows its contribution to the overall record count.
    paired_sets = {key: set() for key in tabs}

    def count_pairs(tid, entry):
        paired = entry['paired']
        if paired and paired['gate']['status'] != 'invalid':
            tabs[tid]['total_paired_episodes'] += paired['n']
            paired_sets[tid].add((entry['report_id'], paired['n']))

    baselines_root = root.parent / 'baselines'
    baseline_path = baselines_root / BASELINE_FILE
    baseline = _safe_load(baseline_path) if baseline_path.is_file() else None
    robustness = _safe_load(baselines_root / 'liberoplus_subset_v1/vla_adapter/robustness.json') or {}
    rows, studies = {}, {}
    if baseline:
        for rid in BASELINE_REPORTS:
            report = _baseline_report(baseline, rid, episodes=False)
            if not report:
                continue
            for e in report['entries']:
                row = _catalog_row(e, 'libero')
                row.update(primary_label='全 40 任务均值', avg_sr=e['sr'], baseline_report_id=rid)
                rows['libero', e['model'], e['method_id'], ''] = row
                count_pairs('libero', e)

    # Pick the largest primary run per suite and method, retaining unique uploaded methods.
    selected = {}
    for e in entries:
        studies.setdefault(e['report_id'], []).append(e)
        name = e['benchmark']
        tid = benchmark_id(name)
        if tid not in tabs:
            continue
        suite = e['task_set']
        if tid == 'libero':
            suite = next((k for k, v in LIBERO_SUITES.items() if name == 'LIBERO-' + v), None)
            if not suite:
                continue
        key = (tid, e['model'], e['method_id'], suite)
        rank = (e['is_primary'], e['n'], e['method_id'].endswith('_512'), e['provenance']['date'])
        if key not in selected or rank > selected[key][0]:
            selected[key] = (rank, e)

    # Count all measured variants, including the isolated ablation, before collapsing aliases.
    # Prefer Long as the primary score when an uploaded LIBERO set covers fewer than four suites.
    ranked = sorted(selected.items(), key=lambda item: (item[0][-1] == 'libero_10', item[1][0]), reverse=True)
    for (tid, name, method, suite), (_, e) in ranked:
        count_pairs(tid, e)
        if method == 'rtn_isolated_5pct':
            continue
        mid = _canonical(e)
        scope = suite if BENCHMARK_CATALOG[tid].separate_suites else ''
        key = (tid, name, mid, scope)
        if key not in rows:
            rows[key] = _catalog_row(e, tid)
            if scope:
                rows[key]['row_id'] += ':' + scope
        row = rows[key]
        if tid == 'libero_plus':
            if row['detail_method_id'] != method or row['detail_report_id'] != e['report_id']:
                continue
            row['suite_scores'] = _dimension_scores(e, tid)
            ref_key = 'rtn_mixed@0.02' if mid == 'rtn_mixed' else mid
            ref = robustness.get('methods', {}).get(ref_key)
            if ref and e['model_family'] == robustness.get('model'):
                row['robustness_reference'] = {'n_tasks': robustness['n_tasks'], 'method': ref_key, 'sr': ref['rate']}
                noise = ref['by_category'].get('Sensor Noise')
                if noise is not None:
                    row['suite_scores'].setdefault('Sensor Noise', {'sr': noise, 'source': 'robustness.json',
                                                                   'n_tasks': robustness['n_tasks']})
        else:
            # A suite such as robotwin2_easy directly measures a column. A
            # suite such as robodojo_sim42 instead supplies a breakdown within
            # that report. Never treat its overall rate as a dimension score.
            column = suite if tid == 'libero' else _dimension_key(tid, suite)
            if column:
                paired = e['paired'] or {}
                row['suite_scores'].setdefault(column, {
                    **paired, 'sr': e['sr'], 'n': e['n'], 'success': e['success'],
                    'fp_ok': paired.get('gate', {}).get('n_fp_ok'), 'n10': paired.get('n10'),
                    'detail_report_id': e['report_id'], 'detail_method_id': e['method_id'],
                })
            if tid != 'libero' and row['detail_report_id'] == e['report_id'] and row['detail_method_id'] == method:
                row['suite_scores'].update(_dimension_scores(e, tid))
                row['primary_label'] = BENCHMARK_CATALOG[tid].columns.get(column, suite)
            if tid == 'libero' and suite == 'libero_10' and row.get('baseline_report_id') == row['detail_report_id']:
                row.update(detail_report_id=e['report_id'], detail_method_id=e['method_id'])
                row['protocol_note'] += f" 榜单为全 40 任务（40 任务 × 50 初态 = 2,000 局）结果，逐层与逐局详情来自 Long {e['n']} 局独立评测。"
        if mid == 'rtn_mixed':
            pair = _selector_pair(studies[e['report_id']])
            if pair:
                row['ablation_pair'] = pair

    labels = SUITE_METHODS.copy()
    names = {name for _, name, _, _ in rows}
    models = [MODEL_NAMES[fam] for fam in BASELINE_REPORTS.values() if MODEL_NAMES[fam] in names]
    models.extend(sorted(names - set(models)))
    for (tid, _, mid, _scope), row in rows.items():
        scores = row['suite_scores']
        if tid == 'libero' and 'baseline_report_id' not in row:
            row['primary_label'] = 'LIBERO-' + LIBERO_SUITES[next(iter(scores))] + ' (10 任务)'
            if len(scores) == len(LIBERO_SUITES):
                cells = scores.values()
                n, success = sum(s['n'] for s in cells), sum(s['success'] for s in cells)
                paired = _combined_stats(cells, row['is_baseline']) if all('gate' in s for s in cells) else None
                row.update(primary_label='全 40 任务均值', primary_n=n, success=success, primary_sr=success / n,
                           avg_sr=success / n, ci95=wilson_ci95(success, n), paired=paired)
        labels.setdefault(mid, row['method_label'])
        tabs[tid]['rows'].append(row)
    model_order = {name: i for i, name in enumerate(models)}
    method_order = {name: i for i, name in enumerate(labels)}
    for tid, t in tabs.items():
        t['rows'].sort(key=lambda r: (model_order[r['model']], method_order[r['canonical_id']]))
        t['open_submission'] = not t['rows']
        if BENCHMARK_CATALOG[tid].separate_suites:
            scopes = {r['task_set'] for r in t['rows']}
            hints = t['template_hint'].split(' / ')
            t['task_sets'] = [h for h in hints if h in scopes] + sorted(scopes - set(hints))
        t['paired_sample_size'] = next(iter(paired_sets[tid]))[1] if len(paired_sets[tid]) == 1 else None
    return {
        'summary': {'n_models': len(models), 'n_benchmarks': len(tabs), 'n_methods': len(labels),
                    'total_paired_episodes': sum(t['total_paired_episodes'] for t in tabs.values())},
        'models': models, 'tabs': list(tabs.values()),
        'methods': [{'id': k, **_method_meta(k, label), 'label': label} for k, label in labels.items()],
    }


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
            tid = benchmark_id(row_list[0]['benchmark'])
            if data.get('episode_rows') or (tid and tid != 'libero' and (root / path.stem).is_dir()):
                _collect_episode_records(path.stem, root, row_list, [], episode_rows=data.get('episode_rows'))
            entries.extend(row_list)
            raw_model = data.get('model') or data.get('checkpoint') or path.stem
            model_name = row_list[0]['model']
            fam = _model_family(raw_model + ' ' + path.stem)
            bench_name, ts = row_list[0]['benchmark'], row_list[0]['task_set']
            ns = [r['n'] for r in row_list]
            min_n, max_n = min(ns), max(ns)
            n_label = f'n={max_n}' if min_n == max_n else f'n={min_n}–{max_n}'
            has_sel = _selector_for(root, fam, path.stem) is not None
            tabs = ['overview'] + (['layers'] if has_sel else []) + ['doctor', 'compare']
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d') if path.exists() else datetime.now(timezone.utc).strftime('%Y-%m-%d')
            fp_row = next((r for r in row_list if r.get('is_baseline')), None)
            fp_ok = fp_row['success'] if fp_row else max_n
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
                'fp_ok': fp_ok,
                'seed': data.get('seed'),
                'hardware': row_list[0]['hardware'],
                'hardware_tier': row_list[0]['provenance']['hardware_tier'],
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
                for rid, src_path, vdoc, model_id, suite in _platform_report_to_closed_loop(rep_file.parents[1], pdata):
                    vpath = root / f'{rid}.json'
                    row_list = _extract_closed_loop(vpath if vpath.exists() else Path(f'{rid}.json'), vdoc, kernel_lookup)
                    if not row_list:
                        continue
                    if benchmark_id(row_list[0]['benchmark']) != 'libero':
                        _collect_episode_records(rid, root, row_list, [], rep_file.parents[1], model_id, suite)
                    mtime = datetime.fromtimestamp(src_path.stat().st_mtime, tz=timezone.utc).strftime('%Y-%m-%d')
                    for e in row_list:
                        e['provenance']['date'] = mtime
                        e['provenance']['file'] = f'platform/{rep_file.parents[1].name}/report/report.json'
                    entries.extend(row_list)
                    raw_model = vdoc.get('model') or rid
                    model_name = row_list[0]['model']
                    fam = _model_family(raw_model + ' ' + rid)
                    bench_name, ts = row_list[0]['benchmark'], row_list[0]['task_set']
                    ns = [r['n'] for r in row_list]
                    min_n, max_n = min(ns), max(ns)
                    n_label = f'n={max_n}' if min_n == max_n else f'n={min_n}–{max_n}'
                    has_sel = _selector_for(root, fam, rid) is not None
                    tabs = ['overview'] + (['layers'] if has_sel else []) + ['doctor', 'compare']
                    fp_row = next((r for r in row_list if r.get('is_baseline')), None)
                    fp_ok = fp_row['success'] if fp_row else max_n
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
                        'fp_ok': fp_ok,
                        'seed': vdoc.get('seed'),
                        'hardware': row_list[0]['hardware'],
                        'hardware_tier': row_list[0]['provenance']['hardware_tier'],
                        'has_selector': has_sel,
                        'is_primary': True,
                        'superseded_by': None,
                        'date': mtime,
                    })

    # Independent suites (e.g. Easy and Hard) cannot supersede one another.
    def report_key(report):
        return report['model'], report['benchmark'], report['task_set']

    best_by_pair = {}
    for r in reports:
        recordings = replay_manifest(root, r['report_id'])
        r['has_replays'] = bool(recordings)
        r['replay_count'] = len(recordings['episodes']) if recordings else 0
        key = report_key(r)
        prev = best_by_pair.get(key)
        if prev is None or (r['max_n'], r['date'], r['n_entries']) > (prev['max_n'], prev['date'], prev['n_entries']):
            best_by_pair[key] = r
    for r in reports:
        winner = best_by_pair[report_key(r)]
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

    reports.sort(key=lambda r: (not r['is_primary'], -r['max_n'], -r['n_entries'], r['group'], r['benchmark']))
    entries.sort(key=lambda r: (not r['is_primary'], -r['n'], r['benchmark'], r['model'], -r['sr']))

    primary_reps = [r for r in reports if r['is_primary']]
    primary_report_id = max(primary_reps, key=lambda r: (r['max_n'], r['n_entries'], r['date']))['report_id'] if primary_reps else None

    contexts = []
    for r in primary_reps:
        cid = f"{r['model_family']}__{r['benchmark'].lower().replace('-', '_')}"
        if benchmark_id(r['benchmark']) not in (None, 'libero', 'libero_plus'):
            cid += '__' + r['task_set']
        is_plus = r['benchmark'] == 'LIBERO-Plus'
        contexts.append({
            'context_id': cid,
            'report_id': r['report_id'],
            'model': r['model'],
            'model_family': r['model_family'],
            'benchmark': r['benchmark'],
            'task_set': r['task_set'],
            'n': r['max_n'],
            'fp_ok': r.get('fp_ok', r['max_n']),
            'n_methods': r['n_entries'],
            'group_by': 'perturbation' if is_plus else 'task',
            'subtitle': '6 类扰动 × 12 局' if (is_plus and r['max_n'] == 72) else (f"{r['max_n']} 局同初态配对"),
            'preview_5pct': (r.get('fp_ok') or 0) < 59,
            'hardware': r.get('hardware'),
            'hardware_tier': r.get('hardware_tier'),
            'seed': r.get('seed'),
            'date': r.get('date'),
            'has_selector': r.get('has_selector', False),
        })

    filters = {
        'models': sorted({e['model'] for e in entries}),
        'benchmarks': sorted({e['benchmark'] for e in entries}),
        'hardware': sorted({e['hardware'] for e in entries}),
        'methods': sorted({e['method_id'] for e in entries}),
        'method_categories': sorted({e['method_category'] for e in entries}),
    }
    return {
        'schema_version': 'leaderboard.v1',
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'primary_report_id': primary_report_id,
        'contexts': contexts,
        **_benchmark_views(contexts, entries),
        'suite_catalog': _suite_catalog(root, entries),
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
    method_category: str | None = None,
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
        if method_category and e['method_category'] != method_category:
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
    if report_id in BASELINE_REPORTS:
        doc = _safe_load(root.parent / 'baselines' / BASELINE_FILE)
        return _baseline_report(doc, report_id) if doc else None
    path = root / f'{report_id}.json'
    data = _safe_load(path) if path.exists() else None
    plat_run_dir: Path | None = None
    plat_model_id: str | None = None
    plat_suite: str | None = None
    if data is None and report_id.startswith('run_') and (root / 'platform').is_dir():
        for rep_file in sorted((root / 'platform').glob('*/report/report.json')):
            pdata = _safe_load(rep_file)
            if not pdata:
                continue
            for rid, _, vdoc, m_id, s_id in _platform_report_to_closed_loop(rep_file.parents[1], pdata):
                if rid == report_id:
                    path = Path(f'{report_id}.json')
                    data = vdoc
                    plat_run_dir = rep_file.parents[1]
                    plat_model_id = m_id
                    plat_suite = s_id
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

    if report_id == FEATURED_REPORT:
        sample_videos = (_safe_load(root / 'sample_videos_manifest.json') or {}).get('videos') or []
    else:
        sample_videos = (replay_manifest(root, report_id) or {}).get('episodes', [])

    episodes_manifest, method_outcomes, task_breakdown = (
        _collect_episode_records(
            report_id, root, entries, sample_videos,
            platform_run_dir=plat_run_dir, platform_model_id=plat_model_id, platform_suite=plat_suite,
            episode_rows=data.get('episode_rows'),
        )
        if kind == 'closed_loop' else ([], {}, [])
    )

    n10_by_method = {
        e['method_label']: e['paired']['n10']
        for e in entries
        if not e['is_baseline'] and e.get('paired') and e['paired'].get('n10', 0) > 0
    }
    rescue_summary = data.get('rescue_summary') or {
        'mode': 'paired_only',
        'total_n10': sum(n10_by_method.values()),
        'n10_by_method': n10_by_method,
        'note': '当前报告已完成逐局配对退化统计（未运行 FP16 逐步接管重放；如需定位具体不可逆步，请对失败的局执行 embodiq rescue）。',
    }

    report = {
        'schema_version': 'report.v1',
        'report_id': report_id,
        'kind': kind,
        'entries': entries,
        'raw': data,
        'episodes_manifest': episodes_manifest,
        'method_outcomes': method_outcomes,
        'task_breakdown': task_breakdown,
        'attached_selector': attached_selector,
        'attached_kernel': attached_kernel,
        'sample_videos': sample_videos,
        'rescue_summary': rescue_summary,
    }
    pair = _selector_pair(entries)
    if pair:
        pair['comparison'] = compare_report_methods(report, 'rtn_isolated_5pct', 'rtn_fine_5pct')
        report['selector_ablation'] = pair
    return report
