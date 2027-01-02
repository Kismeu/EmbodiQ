"""Durable two-GPU batch evaluation, run from the EmbodiQ checkout.

    python tools/resumable_batch.py enqueue --preset v7-expansion
    python tools/resumable_batch.py enqueue jobs.json
    python tools/resumable_batch.py resume --max-parallel-jobs 3
    python tools/resumable_batch.py status
    python tools/resumable_batch.py pause

Enqueue accepts a job, a list of jobs, or {"jobs": [...]}. Resume also recovers
interrupted queues after reboot. Supervisor and worker output goes to results/batch.log.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodiq.batch import BatchQueue, MAX_PARALLEL_JOBS, next_method, parallel_limit
from embodiq.pipeline import ROOT, read
from embodiq.quant_eval import METHODS

SHM = Path("/dev/shm")
ENV_ROOT = Path("/workspace/emb_env")
MANIFEST = "configs/benchmarks/liberoplus_subset_v1.json"
_recovery_lock = threading.Lock()


def v7_expansion():
    # Match the published VLA-Adapter n=72 cohort: the first 12 IDs in each of six categories.
    categories = defaultdict(list)
    for task in read(ROOT / MANIFEST)["tasks"]:
        if task["suite"] == "libero_10" and task["category"] != "Sensor Noise":
            categories[task["category"]].append(task["task_id"])
    plus = sorted(tid for ids in categories.values() for tid in sorted(ids)[:12])
    if len(plus) != 72:
        raise ValueError(f"Expected the 72-task LIBERO-Plus cohort in {MANIFEST}")

    runners = {"ManiSkill3": ("tools/run_maniskill_quant_eval.py", "tabletop_4tasks"),
               "SIMPLER": ("tools/run_simpler_quant_eval.py", "simpler_widowx"),
               "RoboCasa": ("tools/run_robocasa_quant_eval.py", "robocasa_single")}
    robocasa = ["CloseFridge", "OpenDrawer", "OpenCabinet", "CloseToasterOvenDoor"]

    def job(key, model, benchmark, venv, checkpoint, tasks, trials, report, *extra, suite="libero_10"):
        runner, suite = runners.get(benchmark, ("tools/run_lerobot_quant_eval.py", suite))
        out = f"results/closed_loop_{report}_v1"
        half = len(tasks) // 2
        return dict(id=key, title=f"{model} · {benchmark}", model=model, benchmark=benchmark,
                    runner=runner, python=f"/dev/shm/{venv}/bin/python",
                    checkpoint=f"/workspace/emb_env/checkpoints/{checkpoint}", suite=suite,
                    tasks_g0=",".join(map(str, tasks[:half])), tasks_g1=",".join(map(str, tasks[half:])),
                    trials=trials, methods=list(METHODS), out_dir=out, report_json=out + ".json",
                    extra_args=list(extra))

    models = {
        "molmoact2": ("MolmoAct2", "molmo_venv"),
        "smolvla": ("SmolVLA", "lerobot_venv"),
        "xvla": ("X-VLA", "lerobot_venv"),
        "pi05": ("π0.5", "pi_venv"),
        "pi0": ("π0", "pi_venv"),
    }

    def libero(model, subset="long"):
        label, venv = models[model]
        if subset == "liberoplus":
            checkpoint = "smolvla-libero-plus" if model == "smolvla" else f"{model}-libero"
            key = f"{model}_liberoplus"
            return job(key, label, "LIBERO-Plus", venv, checkpoint, plus, 1, key,
                       "--model", model, "--benchmark", "liberoplus", "--benchmark-manifest", MANIFEST)
        key = f"{model}_{subset}"
        return job("molmoact2_libero_long" if key == "molmoact2_long" else key,
                   label, f"LIBERO-{subset.title()}", venv, f"{model}-libero", range(10), 4,
                   f"{key}_n40", "--model", model,
                   suite="libero_10" if subset == "long" else f"libero_{subset}")

    jobs = [
        job("smolvla_robocasa", "SmolVLA", "RoboCasa", "robocasa_venv", "smolvla-robocasa",
            robocasa, 6, "smolvla_robocasa_n24", "--model", "smolvla"),
        libero("smolvla", "liberoplus"),
        libero("molmoact2"),
        job("openvla_maniskill3", "OpenVLA-7B", "ManiSkill3", "maniskill_venv", "openvla-7b-maniskill3",
            ["PickCube-v1", "PushCube-v1", "StackCube-v1", "PullCube-v1"], 10, "openvla7b_maniskill3_n40"),
        job("spatialvla_simpler", "SpatialVLA", "SIMPLER", "simpler_venv", "spatialvla-4b-bridge",
            ["widowx_spoon_on_towel", "widowx_carrot_on_plate", "widowx_stack_cube", "widowx_put_eggplant_in_basket"],
            6, "spatialvla_simpler_n24"),
        job("pi05_robocasa", "π0.5", "RoboCasa", "robocasa_venv", "pi05-robocasa",
            robocasa, 6, "pi05_robocasa_n24", "--model", "pi05"),
        libero("xvla", "liberoplus"),
        libero("pi05", "liberoplus"),
        job("pi0fast_libero", "π0-FAST", "LIBERO-Long", "pi_venv", "pi0fast-libero",
            range(10), 4, "pi0fast_long_n40", "--model", "pi0_fast"),
        *(libero(model) for model in ("smolvla", "xvla", "pi05", "pi0")),
        *(libero(model, suite) for suite in ("spatial", "object", "goal")
          for model in ("molmoact2", "smolvla", "xvla", "pi05")),
    ]
    for index, spec in enumerate(jobs):
        spec["wave"] = 1 if index < 6 else 2 if index < 9 else 3
    return jobs


def recover(job):
    """Stage volatile directories beside their targets so interrupted copies can be retried."""
    python = Path(job["python"])
    venv = python.parent.parent
    snapshot = ENV_ROOT / "venv_snapshots" / f"{venv.name}.tar.gz"
    if venv.parent == SHM and not python.exists() and snapshot.is_file():
        print(f"Restoring {snapshot}", flush=True)
        if venv.exists():
            subprocess.run(["tar", "-xzf", str(snapshot), "-C", str(SHM)], check=True)
        else:
            with tempfile.TemporaryDirectory(dir=SHM) as tmp:
                subprocess.run(["tar", "-xzf", str(snapshot), "-C", tmp], check=True)
                (Path(tmp) / venv.name).rename(venv)
    plus = SHM / "LIBERO-plus"
    source = ENV_ROOT / plus.name
    if "liberoplus" in job["extra_args"] and not plus.exists() and source.is_dir():
        plus.symlink_to(source)


def worker_env(job=None):
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
               TORCHDYNAMO_DISABLE="1", VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json",
               MS2_REAL2SIM_ASSET_DIR=str(ENV_ROOT / "ms2_real2sim_data"), DISPLAY="",
               PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4",
               TF_NUM_INTRAOP_THREADS="3", TF_NUM_INTEROP_THREADS="2",
               PYTHONUNBUFFERED="1", MUJOCO_GL="egl")
    if job:
        lib = Path(job["python"]).parent.parent / "lib"
        if lib.is_dir():
            prev = env.get("LD_LIBRARY_PATH")
            env["LD_LIBRARY_PATH"] = f"{lib}:{prev}" if prev else str(lib)
        libero_src = ENV_ROOT / "LIBERO"
        if "liberoplus" not in job.get("extra_args", []) and libero_src.is_dir():
            prev_py = env.get("PYTHONPATH")
            env["PYTHONPATH"] = f"{libero_src}:{prev_py}" if prev_py else str(libero_src)
    return env


def run_processes(commands, queue, lease):
    """A failed worker stops its sibling. Both are reaped before releasing the GPUs."""
    workers = {}

    def publish():
        if commands and (key := commands[0][1].get("EMBODIQ_BATCH_JOB")):
            queue.set_workers(key, commands[0][1]["EMBODIQ_BATCH_METHOD"],
                              [{"pid": p.pid, "gpu": int(gpu)} for p, gpu in workers.items()])

    try:
        for cmd, env in commands:
            if queue.stop.exists():
                return
            print(f"GPU {env.get('CUDA_VISIBLE_DEVICES', '-')}: {cmd}", flush=True)
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, pass_fds=(lease.fileno(),))
            workers[proc] = env.get("CUDA_VISIBLE_DEVICES")
        publish()
        while workers and not queue.stop.exists():
            for proc in workers.copy():
                code = proc.poll()
                if code is not None:
                    del workers[proc]
                    publish()
                    if code:
                        raise subprocess.CalledProcessError(code, proc.args)
            if workers:
                time.sleep(.25)
    finally:
        for proc in workers:
            with suppress(ProcessLookupError):
                if proc.poll() is None:
                    proc.terminate()
        for proc in workers:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def evaluate_method(queue, job, method, lease):
    with _recovery_lock:
        if queue.stop.exists():
            return
        recover(job)
    env = worker_env(job)
    base = [job["python"], job["runner"], *job["extra_args"]]
    if Path(job["runner"]).name != "run_maniskill_quant_eval.py":
        base.extend(["--suite", job["suite"]])
    out = queue.resolve(job["out_dir"])
    command = [*base, "--checkpoint", job["checkpoint"], "--trials", str(job["trials"]), "--quant", method,
               "--stop-file", str(queue.stop), "--out", str(out / method)]
    workers = [([*command, "--gpu-label", gpu, "--tasks", tasks],
                dict(env, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                     EMBODIQ_BATCH_JOB=job["id"], EMBODIQ_BATCH_METHOD=method))
               for gpu in ("0", "1") if (tasks := job[f"tasks_g{gpu}"])]
    run_processes(workers, queue, lease)
    if queue.stop.exists():
        return
    progress = queue.progress(job)
    if progress["tasks_done"] != progress["tasks_total"]:
        raise RuntimeError(f"Incomplete {job['id']} {method}: {progress}")
    report = queue.resolve(job["report_json"])
    run_processes([([*base, "--out", str(out), "--aggregate-report", str(report)], env)], queue, lease)


def _free_gib():
    """Reserve headroom on the more constrained A800. Estimates cover pending loads."""
    if not shutil.which("nvidia-smi"):
        return 80
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL)
        return min(int(line) for line in output.splitlines()[:2]) / 1024
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[warn] GPU memory query failed, using reservations: {exc}", flush=True)
        return 80


def _reservation(job):
    """Conservative per-shard GiB including calibration, rendering and load peaks."""
    if "7b" in job["model"].lower() or job["id"] == "openvla_maniskill3":
        return 28
    return {"SmolVLA": 10, "X-VLA": 14, "MolmoAct2": 22, "SpatialVLA": 18}.get(job["model"], 18)


def _admit(pending, active, slots, free):
    # Never rely only on free memory: processes may still be loading weights.
    budget = min(72 - sum(map(_reservation, active)), free - 4)
    heavy = any(_reservation(j) >= 28 for j in active)
    busy = {j[k] for j in active for k in ("out_dir", "report_json")}
    for job in pending:
        if slots <= 0:
            return
        cost = _reservation(job)
        targets = {job["out_dir"], job["report_json"]}
        if cost > budget or (cost >= 28 and heavy) or targets & busy:
            continue
        yield job
        slots -= 1
        heavy |= cost >= 28
        budget -= cost
        busy.update(targets)


def _run_arm(queue, job, lease):
    """Commit a method only after both workers and the paired report succeed."""
    key, method = job["id"], job["current_method"]
    error = None
    try:
        evaluate_method(queue, job, method, lease)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        error = str(exc) or type(exc).__name__
        print(f"[{key}/{method}] {error}", file=sys.stderr, flush=True)

    with queue.locked() as state:
        if state["supervisor_pid"] != os.getpid():
            return False
        current = next(j for j in state["jobs"] if j["id"] == key)
        current.pop("workers", None)
        if queue.stop.exists():
            current["status"] = "paused"
            queue.save(state)
            return True
        if error:
            current.update(status="interrupted", error=error, current_method=method)
            queue.save(state)
            return False
        current["completed_methods"].append(method)
        finished = not next_method(current)
        current.update(status="complete" if finished else "idle", current_method=None)
        queue.save(state)
    print(f"[{key}/{method}] published", flush=True)
    if finished and not queue.stop.exists():
        # A replay occupies this job's slot. It must not block other jobs or
        # invalidate the score if a simulator or encoder fails on the rerun.
        cmd = [sys.executable, str(ROOT / "tools/record_paired_replays.py"), "--results-dir", str(queue.root),
               "--report", str(queue.resolve(job["report_json"])), "--max-episodes", "2"]
        try:
            run_processes([(cmd, dict(worker_env(), EMBODIQ_SUPERVISED_REPLAY="1"))], queue, lease)
        except Exception as exc:
            print(f"[warn] {key} replay recording: {exc}", file=sys.stderr, flush=True)
    return True


def supervise(queue, max_parallel_jobs=None):
    limit = parallel_limit(max_parallel_jobs)

    def stop(*_):
        queue.stop.touch()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # Surviving children retain this lock if the supervisor crashes. A new supervisor
    # waits for them before it attempts to resume the same episode files.
    running, failed, turns = {}, set(), defaultdict(int)
    with (queue.root / ".batch.workers.lock").open("a") as lease, ThreadPoolExecutor(max_workers=limit) as pool:
        fcntl.flock(lease, fcntl.LOCK_EX)
        print(f"Supervisor {os.getpid()} ready, max_parallel_jobs={limit}", flush=True)
        while True:
            for future in list(running):
                if future.done():
                    finished = running.pop(future)
                    if not future.result():
                        failed.add(finished["id"])
            if len(running) == limit:
                wait(running, return_when=FIRST_COMPLETED)
                continue
            free = _free_gib() if not queue.stop.exists() else 0
            active = list(running.values())
            busy = {job["id"] for job in active}
            with queue.locked() as state:
                if state["supervisor_pid"] != os.getpid():
                    return 1
                paused = queue.stop.exists()
                unavailable = failed | busy
                pending = [j for j in state["jobs"] if j["id"] not in unavailable and next_method(j)]
                if not running and (paused or not pending):
                    status = "paused" if paused else "partial" if failed else "complete"
                    state.update(status=status, supervisor_pid=None)
                    if failed:
                        state["error"] = "Interrupted jobs: " + ", ".join(sorted(failed))
                    queue.save(state)
                    return 130 if paused else int(bool(failed))
                # Rotate methods within each wave so the initial reports for
                # other benchmarks do not wait for ten methods of one model.
                # Resume in-flight arms before starting fresh ones. If an
                # interrupted arm competes with paused jobs after a repair,
                # admit it first, then fit larger reservations before small ones.
                pending.sort(key=lambda j: (not j.get("current_method"), j["status"] != "interrupted",
                                            j.get("wave", 1), turns[j["id"]],
                                            -_reservation(j) if j.get("current_method") else 0))
                chosen = [] if paused else list(_admit(pending, active, limit - len(active), free))
                for job in chosen:
                    job.update(status="running", current_method=next_method(job))
                    job.pop("error", None)
                    turns[job["id"]] += 1
                if chosen:
                    queue.save(state)
            for job in chosen:
                running[pool.submit(_run_arm, queue, job, lease)] = job
            if not chosen:
                if running:
                    wait(running, timeout=3, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(3)  # capacity is occupied by a different workload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-parallel-jobs", type=parallel_limit,
                        help=f"Concurrent jobs, default EMBODIQ_MAX_PARALLEL_JOBS or {MAX_PARALLEL_JOBS}")
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("status", "pause", "resume", "_run"):
        command = sub.add_parser(action)
        if action in ("resume", "_run"):
            command.add_argument("--max-parallel-jobs", type=parallel_limit, default=argparse.SUPPRESS)
    enqueue = sub.add_parser("enqueue")
    enqueue.add_argument("--reset", action="store_true", help="Replace the stopped queue and import verified results")
    source = enqueue.add_mutually_exclusive_group(required=True)
    source.add_argument("spec", type=Path, nargs="?")
    source.add_argument("--file", type=Path)
    source.add_argument("--preset", choices=["v7-expansion"])
    args = parser.parse_args()
    queue = BatchQueue(args.results_dir)
    if args.command == "_run":
        return supervise(queue, args.max_parallel_jobs)
    if args.command == "enqueue":
        specs = v7_expansion() if args.preset else read(args.spec or args.file)
        if isinstance(specs, dict):
            specs = specs.get("jobs", [specs])
        result = queue.enqueue(specs, reset=args.reset)
    elif args.command == "resume":
        result = queue.resume(args.max_parallel_jobs)
    else:
        result = getattr(queue, args.command)()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
