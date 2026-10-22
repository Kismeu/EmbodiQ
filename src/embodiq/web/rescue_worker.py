"""Run one differential-rescue analysis outside the HTTP server, and own its state file.

    python -m embodiq.web.rescue_worker <run dir> <model> <method> <suite> <gpu> <mode> <record_branch 0|1>

State lives in ``<run>/rescue_jobs/<model>.<method>.<suite>.{json,log,lock,stop}``. The
lock is held for the worker's lifetime, so "running" in the state file with the
lock free means the worker is gone: stopped if a stop was requested, otherwise
interrupted. The worker is the leader of
its own process group, so stopping it stops the evaluator child too.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from embodiq import pipeline as p


def job_paths(root: Path, key: str) -> dict:
    base = Path(root) / 'rescue_jobs'
    return {k: base / f'{key}.{k}' for k in ('json', 'log', 'lock', 'stop')}


def write_state(path: Path, state: dict) -> None:
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False))
    os.replace(tmp, path)


def run(root: Path, key: str, cmd: list[str], env: dict, state: dict) -> int:
    paths = job_paths(root, key)
    with p.lock(paths['lock']):
        state.update(status='running', pid=os.getpid(), started=time.strftime('%Y-%m-%dT%H:%M:%S'))
        write_state(paths['json'], state)
        with paths['log'].open('a') as log:
            log.write(f"$ {' '.join(cmd)}\n")
            log.flush()
            code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        state.update(status='complete' if code == 0 else ('stopped' if code < 0 else 'failed'),
                     returncode=code, finished=time.strftime('%Y-%m-%dT%H:%M:%S'))
        write_state(paths['json'], state)
    return code


def main(argv: list[str]) -> int:
    from embodiq.runner import rescue_command

    root, model, method, suite, gpu, mode, record_branch = argv
    root = Path(root)
    job = next(j for j in p.read(root / 'plan.json')['jobs']
               if (j['model'], j['quant'], j['suite']) == (model, method, suite))
    cmd, env = rescue_command(job, rollout=root / 'results' / method / model / suite, gpu=int(gpu), mode=mode,
                              record_branch=record_branch == '1')
    state = {'model': model, 'method': method, 'suite': suite, 'gpu': int(gpu), 'mode': mode,
             'record_branch': record_branch == '1'}
    return run(root, f'{model}.{method}.{suite}', cmd, env, state)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
