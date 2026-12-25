"""Parallel 2x A800 full-suite runner: completes 8-method n=100 VLA-Adapter + n=40 OpenVLA-7B."""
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

VLA_DIR = ROOT / 'results' / 'closed_loop_vla_adapter_long_n100_v1'
VLA_JSON = ROOT / 'results' / 'closed_loop_vla_adapter_long_n100_v1.json'

OVLA_DIR = ROOT / 'results' / 'closed_loop_openvla7b_long_n40_v1'
OVLA_JSON = ROOT / 'results' / 'closed_loop_openvla7b_long_n40_v1.json'

VLA_NEW = [
    ('gptq_512', 'GPTQ W4 (512行校准)', 0, ['--quant', 'gptq', '--quant-calibration', str(ROOT / 'results' / 'vla_adapter_long_calib_512.pt')]),
    ('fp8', 'FP8 E4M3', 1, ['--quant', 'fp8']),
    ('rtn_isolated_5pct', 'RTN + 单层选层 (5%)', 0, ['--quant', 'rtn', '--keep-bf16', str(ROOT / 'results' / 'vla_adapter_long_keep_isolated.json')]),
    ('awq_512', 'AWQ W4 (512行校准)', 1, ['--quant', 'awq', '--quant-artifact', str(ROOT / 'results' / 'vla_adapter_long_awq_512.pt')]),
]

VLA_ALL = [
    ('fp16', 'FP16 基线'),
    ('rtn_uniform', 'Uniform RTN W4'),
    ('rtn_fine_5pct', 'RTN + 交互选层 (5%)'),
    ('rtn_isolated_5pct', 'RTN + 单层选层 (5%)'),
    ('smoothquant_guarded_512', 'SmoothQuant INT8 (512行防护)'),
    ('gptq_512', 'GPTQ W4 (512行校准)'),
    ('awq_512', 'AWQ W4 (512行校准)'),
    ('fp8', 'FP8 E4M3'),
]

OVLA_ALL = [
    ('fp16', 'FP16 基线', 0, ['--quant', 'fp16']),
    ('rtn_uniform', 'Uniform RTN W4', 1, ['--quant', 'rtn']),
    ('fp8', 'FP8 E4M3', 0, ['--quant', 'fp8']),
]


def _env(repo: str) -> dict[str, str]:
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{ROOT / "src"}:{repo}:/workspace/emb_env/LIBERO'
    env['MUJOCO_GL'] = 'egl'
    return env


def aggregate_dir(out_dir: Path, out_json: Path, model_name: str, trials: int, configs: list[tuple[str, str]]) -> None:
    sys.path.insert(0, str(ROOT / 'src'))
    from embodiq.core.compare import compare_runs

    groups, paired = {}, {}
    fp_dir = out_dir / 'fp16'
    for cid, label in configs:
        cdir = out_dir / cid / 'libero_10'
        files = sorted(cdir.glob('*_task*_results.json'))
        if not files:
            continue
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
            'label': label, 'n': n, 'success': succ,
            'sr': succ / n if n else 0.0,
            'mean_env_steps': sum(steps) / len(steps) if steps else None,
            'query_p50_ms': sorted(latencies)[len(latencies) // 2] if latencies else None,
            'weights_mib': weights[0] if weights else None,
        }
        if cid != 'fp16':
            paired[cid] = compare_runs(fp_dir, out_dir / cid)

    payload = {
        'schema': 'closed_loop_v1',
        'status': 'completed',
        'model': model_name,
        'benchmark': 'libero',
        'task_suite': 'libero_10',
        'device': 'NVIDIA A800-SXM4-80GB',
        'tasks': list(range(10)),
        'trials_per_task': trials,
        'seed': 42,
        'groups': groups,
        'paired_comparisons': paired,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[AGG] Wrote {out_json} ({len(groups)} groups, trials={trials})', flush=True)


def run_wave1_vla() -> None:
    print('=== WAVE 1: 4 concurrent VLA-Adapter LIBERO-Long n=100 jobs on 2x A800 ===', flush=True)
    procs = []
    for cid, _, gpu, extra in VLA_NEW:
        cdir = VLA_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY, '-m', 'embodiq.entry.evaluate',
            '--model', 'vla_adapter', '--checkpoint', VLA_CKPT,
            '--repo-root', '/workspace/emb_env/VLA-Adapter',
            '--suite', 'libero_10', '--trials', '10', '--seed', '42',
            '--gpu', str(gpu), '--out', str(cdir), *extra,
        ]
        log = open(f'/tmp/wave1_{cid}.log', 'w')
        print(f'  spawn {cid} on GPU {gpu}', flush=True)
        procs.append((cid, subprocess.Popen(cmd, env=_env('/workspace/emb_env/VLA-Adapter'), stdout=log, stderr=subprocess.STDOUT), log))
    for cid, p, log in procs:
        rc = p.wait()
        log.close()
        print(f'  finished {cid}: rc={rc}', flush=True)
    aggregate_dir(VLA_DIR, VLA_JSON, 'VLA-Adapter (LIBERO-Long-Pro)', 10, VLA_ALL)


def run_wave2_openvla() -> None:
    print('=== WAVE 2: OpenVLA-7B LIBERO-Long n=40 (3 configs) on 2x A800 ===', flush=True)
    # Run fp16 (GPU 0) + rtn_uniform (GPU 1) in parallel, then fp8 (GPU 0)
    def spawn(cid: str, gpu: int, extra: list[str]):
        cdir = OVLA_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY, '-m', 'embodiq.entry.evaluate',
            '--model', 'openvla', '--checkpoint', OVLA_CKPT,
            '--repo-root', '/workspace/emb_env/openvla',
            '--suite', 'libero_10', '--trials', '4', '--seed', '42',
            '--gpu', str(gpu), '--out', str(cdir), *extra,
        ]
        log = open(f'/tmp/wave2_openvla_{cid}.log', 'w')
        print(f'  spawn openvla/{cid} on GPU {gpu}', flush=True)
        return cid, subprocess.Popen(cmd, env=_env('/workspace/emb_env/openvla'), stdout=log, stderr=subprocess.STDOUT), log

    batch1 = [spawn('fp16', 0, ['--quant', 'fp16']), spawn('rtn_uniform', 1, ['--quant', 'rtn'])]
    for cid, p, log in batch1:
        rc = p.wait()
        log.close()
        print(f'  finished openvla/{cid}: rc={rc}', flush=True)
    cid, p, log = spawn('fp8', 0, ['--quant', 'fp8'])
    rc = p.wait()
    log.close()
    print(f'  finished openvla/{cid}: rc={rc}', flush=True)
    aggregate_dir(OVLA_DIR, OVLA_JSON, 'OpenVLA-7B (openvla-7b-finetuned-libero-10)', 4, [(c, l) for c, l, _, _ in OVLA_ALL])


def main() -> None:
    run_wave1_vla()
    run_wave2_openvla()
    subprocess.run([sys.executable, str(ROOT / 'tools' / 'build_demo_data.py')], check=True)
    print('=== ALL FULL-SUITE LIVE BENCHMARKS COMPLETED ===', flush=True)


if __name__ == '__main__':
    main()
