"""Wave 3 on idle GPU 1: complete remaining 36 LIBERO-Plus tasks so ALL 8 methods align at n=72."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/workspace/embodiq')
PY = '/opt/embodiq_eval_venv/bin/python'
CKPT = '/workspace/emb_env/checkpoints/LIBERO-Long-Pro'
PLUS_DIR = ROOT / 'results' / 'closed_loop_vla_adapter_liberoplus_v1'
PLUS_JSON = ROOT / 'results' / 'closed_loop_vla_adapter_liberoplus_v1.json'

METHODS = [
    ('smoothquant_guarded_512', ['--quant', 'smoothquant', '--quant-calibration', str(ROOT / 'results' / 'vla_adapter_long_calib_512.pt')]),
    ('gptq_512', ['--quant', 'gptq', '--quant-calibration', str(ROOT / 'results' / 'vla_adapter_long_calib_512.pt')]),
    ('fp8', ['--quant', 'fp8']),
    ('awq_512', ['--quant', 'awq', '--quant-artifact', str(ROOT / 'results' / 'vla_adapter_long_awq_512.pt')]),
]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{ROOT / "src"}:/workspace/emb_env/VLA-Adapter:/workspace/emb_env/LIBERO-plus'
    env['MUJOCO_GL'] = 'egl'
    return env


def run_batch(batch: list[tuple[str, list[str]]], missing_csv: str) -> None:
    procs = []
    for cid, extra in batch:
        cdir = PLUS_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY, '-m', 'embodiq.entry.evaluate',
            '--model', 'vla_adapter', '--checkpoint', CKPT,
            '--repo-root', '/workspace/emb_env/VLA-Adapter',
            '--benchmark', 'liberoplus',
            '--benchmark-manifest', '/workspace/embodiq/configs/benchmarks/liberoplus_subset_v1.json',
            '--liberoplus-root', '/dev/shm/LIBERO-plus',
            '--suite', 'libero_10', '--trials', '1', '--seed', '42',
            '--tasks', missing_csv, '--gpu', '1', '--out', str(cdir), *extra,
        ]
        log = open(f'/tmp/wave3_plus_{cid}.log', 'w')
        print(f'[WAVE 3 GPU 1] spawn liberoplus/{cid} (36 missing tasks)', flush=True)
        procs.append((cid, subprocess.Popen(cmd, env=_env(), stdout=log, stderr=subprocess.STDOUT), log))
    for cid, p, log in procs:
        rc = p.wait()
        log.close()
        print(f'[WAVE 3 GPU 1] finished liberoplus/{cid}: rc={rc}', flush=True)


def reaggregate_plus() -> None:
    sys.path.insert(0, str(ROOT / 'src'))
    from embodiq.core.compare import compare_runs

    doc = json.loads(PLUS_JSON.read_text(encoding='utf-8'))
    fp_dir = PLUS_DIR / 'fp16'
    for cid, _ in METHODS:
        cdir = PLUS_DIR / cid / 'libero_10'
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
        old_g = doc['groups'].get(cid) or {}
        doc['groups'][cid] = {
            **old_g,
            'n': n, 'success': succ, 'sr': succ / n if n else 0.0,
            'mean_env_steps': sum(steps) / len(steps) if steps else old_g.get('mean_env_steps'),
            'query_p50_ms': sorted(latencies)[len(latencies) // 2] if latencies else old_g.get('query_p50_ms'),
            'weights_mib': weights[0] if weights else old_g.get('weights_mib'),
        }
        doc['paired_comparisons'][cid] = compare_runs(fp_dir, PLUS_DIR / cid)

    PLUS_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[WAVE 3] Re-aggregated {PLUS_JSON} (all 8 core methods aligned to n=72)', flush=True)


def main() -> None:
    doc = json.loads(PLUS_JSON.read_text(encoding='utf-8'))
    all72 = sorted(t['task_id'] for t in doc['paired_comparisons']['rtn_fine_5pct']['by_task'])
    have36 = sorted(t['task_id'] for t in doc['paired_comparisons']['smoothquant_guarded_512']['by_task'])
    missing = sorted(set(all72) - set(have36))
    print(f'[WAVE 3] Missing {len(missing)} tasks to complete n=72', flush=True)
    if missing:
        csv = ','.join(str(x) for x in missing)
        run_batch(METHODS[:2], csv)
        run_batch(METHODS[2:], csv)
        reaggregate_plus()
        subprocess.run([sys.executable, str(ROOT / 'tools' / 'build_demo_data.py')], check=True)


if __name__ == '__main__':
    main()
