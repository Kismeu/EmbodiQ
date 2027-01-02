"""File-backed batch controls shared by the local workbench and the supervisor CLI."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
import errno
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from embodiq.pipeline import ROOT, read
from embodiq.quant_eval import _atomic, checkpoint_digest, episode_start, run_identity, run_protocol, task_complete

SUPERVISOR = ROOT / "tools/resumable_batch.py"
QUEUE_FILE = "batch_queue.json"
MAX_PARALLEL_JOBS = 3


def parallel_limit(value=None):
    if value is None:
        value = os.environ.get("EMBODIQ_MAX_PARALLEL_JOBS", MAX_PARALLEL_JOBS)
    limit = int(value)
    if limit < 1:
        raise ValueError("max_parallel_jobs must be positive")
    return limit


def _alive(pid):
    if not pid or pid <= 1:
        return False
    try:
        # The detached supervisor leads its own process group. Reject recycled Linux PIDs.
        if os.getpgid(pid) != pid:
            return False
        cmdline = Path(f"/proc/{pid}/cmdline")
        return not cmdline.exists() or os.fsencode(SUPERVISOR) in cmdline.read_bytes().split(b"\0")
    except (ProcessLookupError, FileNotFoundError):
        return False


def _items(value):
    items = value.split(",") if isinstance(value, str) else value
    return [str(item).strip() for item in items if str(item).strip()]


def next_method(job):
    return next((m for m in job["methods"] if m not in job["completed_methods"]), None)


def _job(spec, previous, published=None):
    job = {**previous, **spec}
    required = {"model", "benchmark", "runner", "python", "checkpoint", "trials", "methods", "out_dir", "report_json"}
    missing = sorted(required - job.keys())
    if missing:
        raise ValueError(f"Missing job fields: {', '.join(missing)}")
    job.setdefault("extra_args", [])
    job.setdefault("suite", "libero_10")
    job.setdefault("title", job["id"])
    job["methods"] = list(dict.fromkeys(_items(job["methods"])))
    for key in ("tasks_g0", "tasks_g1"):
        job[key] = ",".join(_items(job.get(key, "")))
    tasks = _items(job["tasks_g0"]) + _items(job["tasks_g1"])
    if not tasks or len(tasks) != len(set(tasks)) or job["trials"] < 1 or not job["methods"]:
        raise ValueError("A job needs distinct tasks, positive trials and at least one method")
    # Extending the method list keeps published work. A new experiment must not inherit it.
    identity = ("model", "benchmark", "runner", "checkpoint", "suite", "trials", "out_dir", "report_json", "extra_args")
    same = previous and all(previous[k] == job[k] for k in identity) and set(tasks) == set(
        _items(previous["tasks_g0"]) + _items(previous["tasks_g1"]))
    completed = previous["completed_methods"] if same else []
    if published is not None:
        completed = published
    if not same:
        job.pop("error", None)
        job.pop("workers", None)
    job.pop("progress", None)
    job["completed_methods"] = [m for m in job["methods"] if m in completed]
    job["current_method"] = next_method(job) if same and previous.get("current_method") else None
    job["status"] = previous.get("status", "idle") if same else "idle"
    if not next_method(job):
        job["status"] = "complete"
        job.pop("error", None)
    elif job["status"] == "complete":
        job["status"] = "idle"
    return job


class BatchQueue:
    def __init__(self, results_dir=ROOT / "results"):
        self.root = Path(results_dir).resolve()
        self.path = self.root / QUEUE_FILE
        self.stop = self.root / ".batch_stop"
        self._mutex = threading.Lock()

    def resolve(self, value):
        path = Path(value)
        if path.is_relative_to("results"):
            return self.root / path.relative_to("results")
        return ROOT / path

    def read(self):
        # Object-backed mounts can briefly serve mixed bytes across a rename.
        # Reopen the file, never salvage a prefix or reset a malformed queue.
        for attempt in range(10):
            try:
                state = read(self.path)
                break
            except FileNotFoundError:
                if attempt == 0 and not self.path.exists():
                    return {"status": "idle", "supervisor_pid": None, "updated_at": None, "jobs": []}
                if attempt == 9:
                    raise
            except (UnicodeDecodeError, json.JSONDecodeError):
                if attempt == 9:
                    raise
            except OSError as exc:
                if attempt == 9 or exc.errno not in (errno.EIO, errno.EBUSY, errno.EAGAIN, errno.ESTALE):
                    raise
            time.sleep(min(2, .05 * 2 ** attempt))
        if state["supervisor_pid"] and not _alive(state["supervisor_pid"]):
            state["supervisor_pid"] = None
        if state["status"] == "running" and not state["supervisor_pid"]:
            state["status"] = "interrupted"
            for job in state["jobs"]:
                if job["status"] == "running":
                    job["status"] = "interrupted"
        if not state["supervisor_pid"]:
            for job in state["jobs"]:
                job.pop("workers", None)
        return state

    @contextmanager
    def locked(self):
        """Serialize short state transitions. Never wait for workers while holding this lock."""
        self.root.mkdir(parents=True, exist_ok=True)
        with self._mutex, (self.root / ".batch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield self.read()

    def save(self, state):
        state["updated_at"] = time.strftime("%FT%T%z")
        _atomic(self.path, state)

    def set_workers(self, key, method, workers):
        """Only the current supervisor may publish the live GPU shards of an arm."""
        with self.locked() as state:
            if state["supervisor_pid"] != os.getpid():
                return
            job = next(j for j in state["jobs"] if j["id"] == key)
            if job["current_method"] == method and job["status"] == "running":
                job["workers"] = workers
                self.save(state)

    def _published(self, job):
        """Trust only published arms backed by a complete, paired set of task files.

        A missing report is left to run_pending, which skips committed episodes
        and rebuilds the report without loading a model. Scan outside the lock.
        """
        report_path = self.resolve(job["report_json"])
        if not report_path.is_file():
            return []
        tasks = set(_items(job["tasks_g0"]) + _items(job["tasks_g1"]))
        extra = job["extra_args"]
        trials = job["trials"]
        try:
            report = read(report_path)
            seed = int(extra[extra.index("--seed") + 1]) if "--seed" in extra else 42
            model = extra[extra.index("--model") + 1] if "--model" in extra else report["model"]
            identity = (model, job["checkpoint"], seed, report.get("checkpoint_sha256"))
            if (report["status"] != "completed" or report["task_suite"] != job["suite"]
                    or report["trials_per_task"] != trials or report["model"] != model
                    or report["checkpoint"] != job["checkpoint"] or report["seed"] != seed
                    or checkpoint_digest(job["checkpoint"]) != identity[-1]):
                return []
            protocol, starts, published = None, {}, []
            for method in dict.fromkeys(["fp16", *job["methods"]]):
                if method != "fp16" and "fp16" not in published:
                    break
                if report["groups"].get(method, {}).get("n") != len(tasks) * trials:
                    continue
                folder = self.resolve(job["out_dir"]) / method / job["suite"]
                seen, arm = set(), {}
                for path in folder.glob("gpu*_task*_results.json"):
                    doc = read(path)
                    if protocol is None:
                        protocol = run_protocol(doc)
                    if (not task_complete(doc) or run_identity(doc) != identity or run_protocol(doc) != protocol
                            or doc["task_suite"] != job["suite"] or doc["quant"]["method"] != method
                            or doc["total_episodes"] != trials):
                        break
                    key = str(doc["episodes"][0]["aux"].get("env_id", doc["task_id"]))
                    if key in seen or key not in tasks:
                        break
                    seen.add(key)
                    for ep in doc["episodes"]:
                        arm[doc["task_id"], ep["episode_idx"]] = episode_start(ep)
                else:
                    if seen == tasks and len(arm) == len(tasks) * trials:
                        if method == "fp16":
                            starts = arm
                        if starts == arm:
                            published.append(method)
            return published
        except (KeyError, OSError, TypeError, ValueError, IndexError):
            return []  # the worker will validate any partial or incompatible files

    def progress(self, job):
        method = job["current_method"] or next_method(job) or job["methods"][-1]
        folder = self.resolve(job["out_dir"]) / method / job["suite"]
        trials = job["trials"]
        tasks = set(_items(job["tasks_g0"]) + _items(job["tasks_g1"]))
        counts, done = {}, set()
        for path in folder.glob("gpu*_task*_results.json"):
            try:
                doc = read(path)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            episodes = doc.get("episodes", [])
            if not episodes or doc.get("quant", {}).get("method") != method:
                continue
            # ManiSkill and SIMPLER use integer IDs in reports and environment names in job specs.
            key = str(episodes[0].get("aux", {}).get("env_id", doc.get("task_id")))
            if (key not in tasks or doc.get("task_suite") != job["suite"]
                    or doc.get("protocol", {}).get("num_trials_per_task") != trials):
                continue
            counts[key] = max(counts.get(key, 0), len(episodes))
            if len(episodes) == trials and task_complete(doc):
                done.add(key)
        return {"method": method, "tasks_done": len(done), "tasks_total": len(tasks),
                "episodes_done": sum(counts.values()), "episodes_total": len(tasks) * trials,
                "partial_tasks": {key: n for key, n in counts.items() if key not in done}}

    def status(self):
        state = self.read()
        state["supervisor_alive"] = bool(state["supervisor_pid"])
        state["active_jobs"] = [job["id"] for job in state["jobs"] if job["status"] == "running"]
        state["workers"] = [dict(worker, job_id=job["id"], method=job["current_method"])
                            for job in state["jobs"] for worker in job.get("workers", [])]
        for job in state["jobs"]:
            job["progress"] = self.progress(job)
        return state

    def enqueue(self, specs, *, reset=False):
        specs = list(specs)
        # A partial edit (such as renaming a job) does not invalidate queue
        # progress. Fresh specs can import published results after a reset.
        fresh = [_job(s, {}) for s in specs if "report_json" in s and "runner" in s and "methods" in s]
        with ThreadPoolExecutor(max_workers=6) as pool:
            published = {j["id"]: methods for j, methods in zip(fresh, pool.map(self._published, fresh))}
        with self.locked() as state:
            if reset:
                if state["supervisor_pid"]:
                    raise ValueError("Pause the active supervisor before resetting the queue")
                state.update(status="idle", jobs=[])
                state.pop("error", None)
            jobs = {job["id"]: job for job in state["jobs"]}
            for spec in specs:
                key = spec["id"]
                old = jobs.get(key, {})
                imported = published.get(key) if not old or old.get("status") != "running" else None
                new = _job(spec, old, imported)
                if old.get("status") == "running" and old != new:
                    raise ValueError(f"Pause {key} before changing its configuration")
                jobs[key] = new
            state["jobs"] = list(jobs.values())
            if state["status"] == "complete" and any(next_method(j) for j in state["jobs"]):
                state["status"] = "idle"
            self.save(state)
        return self.status()

    def pause(self):
        with self.locked() as state:
            self.stop.touch()
            pid = state["supervisor_pid"]
            if state["status"] != "complete":
                state["status"] = "paused"
                for job in state["jobs"]:
                    if job["status"] == "running":
                        job["status"] = "paused"
            self.save(state)
            if pid and pid != os.getpgrp():
                with suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGTERM)
        return self.status()

    def _launch(self, limit):
        cmd = [sys.executable, "-u", str(SUPERVISOR), "--results-dir", str(self.root), "_run",
               "--max-parallel-jobs", str(limit)]
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        with (self.root / "batch.log").open("a") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        threading.Thread(target=proc.wait, daemon=True).start()
        return proc.pid

    def resume(self, max_parallel_jobs=None):
        limit = parallel_limit(max_parallel_jobs)
        with self.locked() as state:
            if not state["supervisor_pid"]:
                self.stop.unlink(missing_ok=True)
                if any(next_method(j) for j in state["jobs"]):
                    state.update(status="running", max_parallel_jobs=limit, supervisor_pid=self._launch(limit))
                else:
                    state["status"] = "complete" if state["jobs"] else "idle"
                state.pop("error", None)
                self.save(state)
        return self.status()
