"""Phase 4.1: Run n=100 (10 tasks x 10 trials) paired LIBERO-Long benchmark on 2 GPUs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/workspace/embodiq')
PY = '/opt/embodiq_eval_venv/bin/python'
CKPT = '/workspace/emb_env/checkpoints/LIBERO-Long-Pro'
OUT_DIR = ROOT / 'results' / 'closed_loop_vla_adapter_long_n100_v1'
OUT_JSON = ROOT / 'results' / 'closed_loop_vla_adapter_long_n100_v1.json'

CONFIGS = [
    ('fp16', 'FP16 基线', ['--quant', 'fp16']),
    ('rtn_uniform', 'Uniform RTN W4', ['--quant', 'rtn']),
    ('rtn_fine_5pct', 'RTN + 交互选层 (5%)', ['--quant', 'rtn', '--keep-bf16', str(ROOT / 'results' / 'vla_adapter_long_keep_fine.json')]),
    ('smoothquant_guarded_512', 'SmoothQuant INT8 (512行)', ['--quant', 'smoothquant', '--quant-calibration', str(ROOT / 'results' / 'vla_adapter_long_calib_512.pt')]),
]


def run_config(cid: str, extra: list[str]) -> None:
    cdir = OUT_DIR / cid
    cdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{ROOT / "src"}:/workspace/emb_env/VLA-Adapter:/workspace/emb_env/LIBERO'
    env['MUJOCO_GL'] = 'egl'
    base = [
        PY, '-m', 'embodiq.entry.evaluate',
        '--model', 'vla_adapter', '--checkpoint', CKPT,
        '--repo-root', '/workspace/emb_env/VLA-Adapter',
        '--suite', 'libero_10', '--trials', '10', '--seed', '42',
        '--out', str(cdir), *extra,
    ]
    p0 = subprocess.Popen([*base, '--gpu', '0', '--tasks', '0,1,2,3,4'], env=env)
    p1 = subprocess.Popen([*base, '--gpu', '1', '--tasks', '5,6,7,8,9'], env=env)
    r0, r1 = p0.wait(), p1.wait()
    if r0 or r1:
        raise SystemExit(f'{cid} failed: gpu0={r0}, gpu1={r1}')


def aggregate() -> None:
    sys.path.insert(0, str(ROOT / 'src'))
    from embodiq.core.compare import compare_runs

    groups = {}
    paired = {}
    fp_dir = OUT_DIR / 'fp16'
    for cid, label, _ in CONFIGS:
        cdir = OUT_DIR / cid / 'libero_10'
        files = sorted(cdir.glob('*_task*_results.json'))
        n = succ = 0
        steps, latencies, weights = [], [], []
        for f in files:
            d = json.loads(f.read_text())
            n += int(d['total_episodes'])
            succ += int(d['successes'])
            for ep in d.get('episodes') or []:
                if ep.get('steps') is not None:
                    steps.append(float(ep['steps']))
                if ep.get('query_p50_ms') is not None:
                    latencies.append(float(ep['query_p50_ms']))
            w = (d.get('run') or {}).get('weights_mib')
            if w is not None:
                weights.append(float(w))
        groups[cid] = {
            'label': label,
            'n': n,
            'success': succ,
            'sr': succ / n if n else 0.0,
            'mean_env_steps': sum(steps) / len(steps) if steps else None,
            'query_p50_ms': sorted(latencies)[len(latencies) // 2] if latencies else None,
            'weights_mib': weights[0] if weights else None,
        }
        if cid != 'fp16':
            paired[cid] = compare_runs(fp_dir, OUT_DIR / cid)

    payload = {
        'schema': 'closed_loop_v1',
        'status': 'completed',
        'model': 'VLA-Adapter (LIBERO-Long-Pro)',
        'benchmark': 'libero',
        'task_suite': 'libero_10',
        'tasks': list(range(10)),
        'trials_per_task': 10,
        'seed': 42,
        'groups': groups,
        'paired_comparisons': paired,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Wrote {OUT_JSON} with {len(groups)} groups (n={groups["fp16"]["n"]})')


def main() -> None:
    for cid, _, extra in CONFIGS:
        print(f'=== Running {cid} (100 eps on 2x A800) ===', flush=True)
        run_config(cid, extra)
    aggregate()
    subprocess.run([sys.executable, str(ROOT / 'tools' / 'build_demo_data.py')], check=True)


if __name__ == '__main__':
    main()
