"""Run real paired closed-loop evaluations for the 6 new VLA/industrial quant methods on 2x A800."""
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
PLUS_DIR = ROOT / 'results' / 'closed_loop_vla_adapter_liberoplus_v1'
PLUS_JSON = ROOT / 'results' / 'closed_loop_vla_adapter_liberoplus_v1.json'
OVLA_DIR = ROOT / 'results' / 'closed_loop_openvla7b_long_n40_v1'
OVLA_JSON = ROOT / 'results' / 'closed_loop_openvla7b_long_n40_v1.json'

NEW_VLA_METHODS = [
    ('quantvla', 'QuantVLA (CVPR 2026)', ['--quant', 'quantvla', '--quant-calibration', CALIB_512]),
    ('qvla', 'QVLA (ICLR 2026)', ['--quant', 'qvla', '--quant-calibration', CALIB_512]),
    ('eaqvla', 'EaqVLA (2025)', ['--quant', 'eaqvla', '--quant-calibration', CALIB_512]),
    ('quarot', 'QuaRot (Hadamard W4A8)', ['--quant', 'quarot']),
    ('nf4', 'NF4 (NormalFloat-4)', ['--quant', 'nf4']),
    ('hqq', 'HQQ (Half-Quadratic W4)', ['--quant', 'hqq']),
]

NEW_OVLA_METHODS = [
    ('quarot', 'QuaRot (Hadamard W4A8)', ['--quant', 'quarot']),
    ('nf4', 'NF4 (NormalFloat-4)', ['--quant', 'nf4']),
    ('hqq', 'HQQ (Half-Quadratic W4)', ['--quant', 'hqq']),
]


def _env(libero_path: str, gpu: str = '0') -> dict[str, str]:
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    env['MUJOCO_EGL_DEVICE_ID'] = gpu
    env['PYTHONPATH'] = f'{ROOT / "src"}:/workspace/emb_env/VLA-Adapter:/workspace/emb_env/openvla:{libero_path}'
    env['MUJOCO_GL'] = 'egl'
    return env


def _summarize_dir(cdir: Path, label: str) -> dict:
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
        'label': label,
        'n': n,
        'success': succ,
        'sr': succ / n if n else 0.0,
        'mean_env_steps': sum(steps) / len(steps) if steps else None,
        'query_p50_ms': sorted(latencies)[len(latencies) // 2] if latencies else None,
        'weights_mib': weights[0] if weights else None,
    }


def merge_into_report(report_json: Path, report_dir: Path, methods: list[tuple[str, str, list[str]]]) -> None:
    sys.path.insert(0, str(ROOT / 'src'))
    from embodiq.core.compare import compare_runs

    doc = json.loads(report_json.read_text(encoding='utf-8'))
    fp_dir = report_dir / 'fp16'
    for cid, label, _ in methods:
        cdir = report_dir / cid
        if not (cdir / 'libero_10').is_dir():
            continue
        summary = _summarize_dir(cdir, label)
        if summary['n'] == 0:
            continue
        doc['groups'][cid] = summary
        doc['paired_comparisons'][cid] = compare_runs(fp_dir, cdir)
        print(f'[AGG] {report_json.name} <- {cid}: {summary["success"]}/{summary["n"]} ({summary["sr"]*100:.1f}%)', flush=True)
    report_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')


def run_vla_long_pair(batch: list[tuple[str, str, list[str]]]) -> None:
    """Run up to 2 methods in parallel (each split across GPU 0 tasks 0-4 and GPU 1 tasks 5-9)."""
    procs = []
    env = _env('/workspace/emb_env/LIBERO')
    for cid, _, extra in batch:
        cdir = LONG_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        base = [
            PY, '-m', 'embodiq.entry.evaluate',
            '--model', 'vla_adapter', '--checkpoint', VLA_CKPT,
            '--repo-root', '/workspace/emb_env/VLA-Adapter',
            '--suite', 'libero_10', '--trials', '10', '--seed', '42',
            '--out', str(cdir), *extra,
        ]
        for gpu, tasks in (('0', '0,1,2,3,4'), ('1', '5,6,7,8,9')):
            log = open(f'/tmp/exp_long_{cid}_g{gpu}.log', 'w')
            print(f'[LONG] spawn {cid} gpu={gpu} tasks={tasks}', flush=True)
            procs.append((f'{cid}:g{gpu}', subprocess.Popen([*base, '--gpu', gpu, '--tasks', tasks], env=env, stdout=log, stderr=subprocess.STDOUT), log))
    for tag, p, log in procs:
        rc = p.wait()
        log.close()
        print(f'[LONG] done {tag} rc={rc}', flush=True)


def run_vla_plus() -> None:
    doc = json.loads(PLUS_JSON.read_text(encoding='utf-8'))
    all72 = sorted(t['task_id'] for t in doc['paired_comparisons']['rtn_fine_5pct']['by_task'])
    half = len(all72) // 2
    t0 = ','.join(str(x) for x in all72[:half])
    t1 = ','.join(str(x) for x in all72[half:])
    lp_root = '/dev/shm/LIBERO-plus' if Path('/dev/shm/LIBERO-plus').is_dir() else '/workspace/emb_env/LIBERO-plus'
    env = _env('/workspace/emb_env/LIBERO-plus')
    for i in range(0, len(NEW_VLA_METHODS), 2):
        batch = NEW_VLA_METHODS[i: i + 2]
        procs = []
        for cid, _, extra in batch:
            cdir = PLUS_DIR / cid
            cdir.mkdir(parents=True, exist_ok=True)
            base = [
                PY, '-m', 'embodiq.entry.evaluate',
                '--model', 'vla_adapter', '--checkpoint', VLA_CKPT,
                '--repo-root', '/workspace/emb_env/VLA-Adapter',
                '--benchmark', 'liberoplus',
                '--benchmark-manifest', str(ROOT / 'configs/benchmarks/liberoplus_subset_v1.json'),
                '--liberoplus-root', lp_root,
                '--suite', 'libero_10', '--trials', '1', '--seed', '42',
                '--out', str(cdir), *extra,
            ]
            for gpu, tasks in (('0', t0), ('1', t1)):
                log = open(f'/tmp/exp_plus_{cid}_g{gpu}.log', 'w')
                print(f'[PLUS] spawn {cid} gpu={gpu}', flush=True)
                procs.append((f'{cid}:g{gpu}', subprocess.Popen([*base, '--gpu', gpu, '--tasks', tasks], env=env, stdout=log, stderr=subprocess.STDOUT), log))
        for tag, p, log in procs:
            rc = p.wait()
            log.close()
            print(f'[PLUS] done {tag} rc={rc}', flush=True)
        merge_into_report(PLUS_JSON, PLUS_DIR, batch)


def run_openvla_long() -> None:
    env = _env('/workspace/emb_env/LIBERO')
    for cid, _, extra in NEW_OVLA_METHODS:
        cdir = OVLA_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        base = [
            PY, '-m', 'embodiq.entry.evaluate',
            '--model', 'openvla', '--checkpoint', OVLA_CKPT,
            '--repo-root', '/workspace/emb_env/openvla',
            '--suite', 'libero_10', '--trials', '4', '--seed', '42',
            '--out', str(cdir), *extra,
        ]
        procs = []
        for gpu, tasks in (('0', '0,1,2,3,4'), ('1', '5,6,7,8,9')):
            log = open(f'/tmp/exp_ovla_{cid}_g{gpu}.log', 'w')
            print(f'[OPENVLA] spawn {cid} gpu={gpu} tasks={tasks}', flush=True)
            procs.append((f'{cid}:g{gpu}', subprocess.Popen([*base, '--gpu', gpu, '--tasks', tasks], env=env, stdout=log, stderr=subprocess.STDOUT), log))
        for tag, p, log in procs:
            rc = p.wait()
            log.close()
            print(f'[OPENVLA] done {tag} rc={rc}', flush=True)
        merge_into_report(OVLA_JSON, OVLA_DIR, [(cid, _, extra)])


def main() -> None:
    # Wave 1: VLA-Adapter LIBERO-Long (n=100) for all 6 new VLA/industrial methods (2 concurrent across dual A800)
    for i in range(0, len(NEW_VLA_METHODS), 2):
        batch = NEW_VLA_METHODS[i: i + 2]
        run_vla_long_pair(batch)
        merge_into_report(LONG_JSON, LONG_DIR, batch)
    # Wave 2: VLA-Adapter LIBERO-Plus (n=72) for all 6 new methods
    run_vla_plus()
    # Wave 3: OpenVLA-7B LIBERO-Long (n=40) for calibration-free methods (QuaRot, NF4, HQQ)
    run_openvla_long()
    print('[EXPANSION] ALL PAIRED CLOSED-LOOP EVALUATIONS COMPLETE!', flush=True)


if __name__ == '__main__':
    main()
