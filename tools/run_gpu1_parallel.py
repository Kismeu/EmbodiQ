"""Dedicated physical GPU 1 parallel runner (CUDA_VISIBLE_DEVICES=1) to saturate A800 GPU 1 alongside GPU 0."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/workspace/embodiq')
PY = '/opt/embodiq_eval_venv/bin/python'
VLA_CKPT = '/workspace/emb_env/checkpoints/LIBERO-Long-Pro'
OVLA_CKPT = '/workspace/emb_env/checkpoints/openvla-7b-finetuned-libero-10'
CALIB_512 = str(ROOT / 'results' / 'vla_adapter_long_calib_512.pt')

LONG_DIR = ROOT / 'results' / 'closed_loop_vla_adapter_long_n100_v1'
LONG_JSON = ROOT / 'results' / 'closed_loop_vla_adapter_long_n100_v1.json'
OVLA_DIR = ROOT / 'results' / 'closed_loop_openvla7b_long_n40_v1'
OVLA_JSON = ROOT / 'results' / 'closed_loop_openvla7b_long_n40_v1.json'


def _gpu1_env() -> dict[str, str]:
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '1'
    env['MUJOCO_EGL_DEVICE_ID'] = '1'
    env['MUJOCO_GL'] = 'egl'
    env['PYTHONPATH'] = f'{ROOT / "src"}:/workspace/emb_env/VLA-Adapter:/workspace/emb_env/openvla:/workspace/emb_env/LIBERO'
    return env


def _summarize(cdir: Path, label: str) -> dict:
    files = sorted((cdir / 'libero_10').glob('*_task*_results.json'))
    n = succ = 0
    steps, latencies, weights = [], [], []
    for f in files:
        d = json.loads(f.read_text(encoding='utf-8'))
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
    return {
        'label': label, 'n': n, 'success': succ, 'sr': succ / n if n else 0.0,
        'mean_env_steps': sum(steps) / len(steps) if steps else None,
        'query_p50_ms': sorted(latencies)[len(latencies) // 2] if latencies else None,
        'weights_mib': weights[0] if weights else None,
    }


def merge(report_json: Path, report_dir: Path, cid: str, label: str) -> None:
    sys.path.insert(0, str(ROOT / 'src'))
    from embodiq.core.compare import compare_runs
    doc = json.loads(report_json.read_text(encoding='utf-8'))
    cdir = report_dir / cid
    s = _summarize(cdir, label)
    if s['n'] > 0:
        doc['groups'][cid] = s
        doc['paired_comparisons'][cid] = compare_runs(report_dir / 'fp16', cdir)
        report_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[GPU1 AGG] {report_json.name} <- {cid}: {s["success"]}/{s["n"]} ({s["sr"]*100:.1f}%)', flush=True)


def main() -> None:
    env = _gpu1_env()
    # Batch A on GPU 1 (total ~32 GB / 80 GB VRAM):
    # - VLA-Adapter eaqvla (tasks 0-4 and 5-9, ~4.5 GB x 2)
    # - OpenVLA-7B quarot (tasks 0-4 and 5-9, ~12 GB x 2)
    jobs_a = [
        ('vla_eaqvla_a', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'vla_adapter', '--checkpoint', VLA_CKPT,
                          '--repo-root', '/workspace/emb_env/VLA-Adapter', '--suite', 'libero_10', '--trials', '10',
                          '--seed', '42', '--gpu', '0', '--tasks', '0,1,2,3,4', '--out', str(LONG_DIR / 'eaqvla'),
                          '--quant', 'eaqvla', '--quant-calibration', CALIB_512]),
        ('vla_eaqvla_b', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'vla_adapter', '--checkpoint', VLA_CKPT,
                          '--repo-root', '/workspace/emb_env/VLA-Adapter', '--suite', 'libero_10', '--trials', '10',
                          '--seed', '42', '--gpu', '1', '--tasks', '5,6,7,8,9', '--out', str(LONG_DIR / 'eaqvla'),
                          '--quant', 'eaqvla', '--quant-calibration', CALIB_512]),
        ('ovla_quarot_a', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'openvla', '--checkpoint', OVLA_CKPT,
                           '--repo-root', '/workspace/emb_env/openvla', '--suite', 'libero_10', '--trials', '4',
                           '--seed', '42', '--gpu', '0', '--tasks', '0,1,2,3,4', '--out', str(OVLA_DIR / 'quarot'),
                           '--quant', 'quarot']),
        ('ovla_quarot_b', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'openvla', '--checkpoint', OVLA_CKPT,
                           '--repo-root', '/workspace/emb_env/openvla', '--suite', 'libero_10', '--trials', '4',
                           '--seed', '42', '--gpu', '1', '--tasks', '5,6,7,8,9', '--out', str(OVLA_DIR / 'quarot'),
                           '--quant', 'quarot']),
    ]
    procs = []
    for tag, cmd in jobs_a:
        log = open(f'/tmp/gpu1_{tag}.log', 'w')
        print(f'[GPU1] spawn {tag}', flush=True)
        procs.append((tag, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    for tag, p, log in procs:
        rc = p.wait()
        log.close()
        print(f'[GPU1] done {tag} rc={rc}', flush=True)
    merge(LONG_JSON, LONG_DIR, 'eaqvla', 'EaqVLA (2025)')
    merge(OVLA_JSON, OVLA_DIR, 'quarot', 'QuaRot (Hadamard W4A8)')

    # Batch B on GPU 1: OpenVLA-7B nf4 & hqq in parallel (~48 GB / 80 GB VRAM)
    jobs_b = [
        ('ovla_nf4_a', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'openvla', '--checkpoint', OVLA_CKPT,
                        '--repo-root', '/workspace/emb_env/openvla', '--suite', 'libero_10', '--trials', '4',
                        '--seed', '42', '--gpu', '0', '--tasks', '0,1,2,3,4', '--out', str(OVLA_DIR / 'nf4'), '--quant', 'nf4']),
        ('ovla_nf4_b', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'openvla', '--checkpoint', OVLA_CKPT,
                        '--repo-root', '/workspace/emb_env/openvla', '--suite', 'libero_10', '--trials', '4',
                        '--seed', '42', '--gpu', '1', '--tasks', '5,6,7,8,9', '--out', str(OVLA_DIR / 'nf4'), '--quant', 'nf4']),
        ('ovla_hqq_a', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'openvla', '--checkpoint', OVLA_CKPT,
                        '--repo-root', '/workspace/emb_env/openvla', '--suite', 'libero_10', '--trials', '4',
                        '--seed', '42', '--gpu', '0', '--tasks', '0,1,2,3,4', '--out', str(OVLA_DIR / 'hqq'), '--quant', 'hqq']),
        ('ovla_hqq_b', [PY, '-m', 'embodiq.entry.evaluate', '--model', 'openvla', '--checkpoint', OVLA_CKPT,
                        '--repo-root', '/workspace/emb_env/openvla', '--suite', 'libero_10', '--trials', '4',
                        '--seed', '42', '--gpu', '1', '--tasks', '5,6,7,8,9', '--out', str(OVLA_DIR / 'hqq'), '--quant', 'hqq']),
    ]
    procs = []
    for tag, cmd in jobs_b:
        log = open(f'/tmp/gpu1_{tag}.log', 'w')
        print(f'[GPU1] spawn {tag}', flush=True)
        procs.append((tag, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    for tag, p, log in procs:
        rc = p.wait()
        log.close()
        print(f'[GPU1] done {tag} rc={rc}', flush=True)
    merge(OVLA_JSON, OVLA_DIR, 'nf4', 'NF4 (NormalFloat-4)')
    merge(OVLA_JSON, OVLA_DIR, 'hqq', 'HQQ (Half-Quadratic W4)')
    print('[GPU1] ALL PARALLEL GPU 1 EVALUATIONS COMPLETE!', flush=True)


if __name__ == '__main__':
    main()
