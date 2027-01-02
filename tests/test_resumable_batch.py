"""Exercise the detached supervisor with two CPU workers and isolated result files."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import threading

import pytest

from embodiq.batch import BatchQueue, SUPERVISOR
from embodiq.pipeline import ROOT, read
from embodiq.runner import _atomic
from test_web import app, http, wait_until  # noqa: F401

sys.path.insert(0, str(ROOT / "tools"))
import resumable_batch as batch


def cli(tmp_path, *args):
    output = subprocess.check_output([sys.executable, str(SUPERVISOR), "--results-dir", str(tmp_path), *args])
    return json.loads(output)


def test_preset_matches_published_cohort_and_merges(tmp_path):
    state = cli(tmp_path, "enqueue", "--preset", "v7-expansion")
    assert state["status"] == "idle" and not state["supervisor_alive"]
    jobs = state["jobs"]
    assert [j["id"] for j in jobs] == [
        "smolvla_robocasa", "smolvla_liberoplus", "molmoact2_libero_long", "openvla_maniskill3",
        "spatialvla_simpler", "pi05_robocasa", "xvla_liberoplus", "pi05_liberoplus", "pi0fast_libero",
        "smolvla_long", "xvla_long", "pi05_long", "pi0_long",
        *(f"{model}_{suite}" for suite in ("spatial", "object", "goal")
          for model in ("molmoact2", "smolvla", "xvla", "pi05")),
    ]
    assert [j["progress"]["episodes_total"] for j in jobs] == [24, 72, 40, 40, 24, 24, 72, 72] + [40] * 17
    assert all(j["methods"] == ["fp16", "fp8", "smoothquant", "quantvla", "qvla", "eaqvla",
                                 "quarot", "nf4", "hqq", "rtn"] for j in jobs)
    assert len({j["report_json"] for j in jobs}) == 25
    for j in jobs[13:]:
        assert j["suite"] == "libero_" + j["id"].split("_")[-1]
        assert j["trials"] == 4 and j["tasks_g0"] == "0,1,2,3,4" and j["tasks_g1"] == "5,6,7,8,9"
    for j in jobs:
        if j["model"] == "MolmoAct2":
            assert j["python"] == "/dev/shm/molmo_venv/bin/python"
            assert j["checkpoint"].endswith("/molmoact2-libero")
            assert j["extra_args"] == ["--model", "molmoact2"]
    assert all((ROOT / j["runner"]).is_file() for j in jobs)
    by_id = {j["id"]: j for j in jobs}
    assert by_id["pi0fast_libero"]["extra_args"] == ["--model", "pi0_fast"]
    reference = read(ROOT / "results/closed_loop_vla_adapter_liberoplus_v1.json")
    expected = sorted(row["task_id"] for row in reference["paired_comparisons"]["rtn_fine_5pct"]["by_task"])
    for gpu in (0, 1):
        tasks = by_id["smolvla_liberoplus"][f"tasks_g{gpu}"]
        assert list(map(int, tasks.split(","))) == expected[gpu * 36:(gpu + 1) * 36]
    for model in ("pi05", "smolvla"):
        job = by_id[f"{model}_robocasa"]
        assert (job["runner"], job["suite"]) == ("tools/run_robocasa_quant_eval.py", "robocasa_single")
        assert job["python"] == "/dev/shm/robocasa_venv/bin/python"
        assert job["checkpoint"] == f"/workspace/emb_env/checkpoints/{model}-robocasa"
        assert job["extra_args"] == ["--model", model]
        assert job["tasks_g0"] == "CloseFridge,OpenDrawer"
        assert job["tasks_g1"] == "OpenCabinet,CloseToasterOvenDoor"
        assert job["report_json"] == f"results/closed_loop_{model}_robocasa_n24_v1.json"

    path = tmp_path / "batch_queue.json"
    saved = read(path)
    saved["jobs"][0].update(completed_methods=["fp16"], current_method="fp8", status="paused")
    saved["status"] = "paused"
    _atomic(path, saved)
    spec = tmp_path / "jobs.json"
    _atomic(spec, {"jobs": [{"id": jobs[0]["id"], "title": "new name"}]})
    merged = cli(tmp_path, "enqueue", str(spec))
    assert merged["status"] == "paused" and len(merged["jobs"]) == len(jobs)
    assert merged["jobs"][0]["title"] == "new name"
    assert merged["jobs"][0]["completed_methods"] == ["fp16"]
    assert merged["jobs"][0]["current_method"] == "fp8"
    assert "progress" not in read(path)["jobs"][0]


def test_reboot_progress_from_atomic_task_files(tmp_path):
    queue = BatchQueue(tmp_path)
    job = next(j for j in batch.v7_expansion() if j["id"] == "openvla_maniskill3")
    queue.enqueue([job])
    state = queue.read()
    state.update(status="running", supervisor_pid=99999999)
    state["jobs"][0].update(status="running", current_method="fp8", completed_methods=["fp16"])
    queue.save(state)
    folder = queue.resolve(job["out_dir"]) / "fp8" / job["suite"]
    tasks = (job["tasks_g0"] + "," + job["tasks_g1"]).split(",")
    for tid, count in enumerate([10, 3, 7]):
        doc = {"task_id": tid, "task_suite": job["suite"], "total_episodes": count, "partial": count < 10,
               "quant": {"method": "fp8"}, "run": {"status": "ok"}, "protocol": {"num_trials_per_task": 10},
               "episodes": [{"episode_idx": i, "aux": {"env_id": tasks[tid]}} for i in range(count)]}
        _atomic(folder / f"gpu{tid // 2}_task{tid}_results.json", doc)
    (folder / "gpu1_task3_results.json").write_text("{")
    resumed = cli(tmp_path, "status")
    assert resumed["status"] == "interrupted" and not resumed["supervisor_alive"]
    assert resumed["jobs"][0]["status"] == "interrupted"
    assert resumed["jobs"][0]["progress"] == {
        "method": "fp8", "tasks_done": 1, "tasks_total": 4, "episodes_done": 20, "episodes_total": 40,
        "partial_tasks": {"PushCube-v1": 3, "StackCube-v1": 7},
    }


def test_final_report_and_invalid_enqueue_do_not_lose_state(tmp_path):
    queue = BatchQueue(tmp_path)
    queue.enqueue(batch.v7_expansion())
    before = queue.path.read_bytes()
    with pytest.raises(ValueError, match="Missing job fields"):
        queue.enqueue([{"id": "bad", "methods": ["fp16"]}])
    assert queue.path.read_bytes() == before
    state = queue.read()
    for job in state["jobs"]:
        job.update(status="complete", completed_methods=job["methods"])
    state.update(status="running", supervisor_pid=99999999)
    queue.save(state)
    assert queue.resume()["status"] == "complete" and not queue.status()["supervisor_alive"]


def test_volatile_directories_are_recovered_once(tmp_path, monkeypatch):
    shm, source = tmp_path / "shm", tmp_path / "env"
    monkeypatch.setattr(batch, "SHM", shm)
    monkeypatch.setattr(batch, "ENV_ROOT", source)
    shm.mkdir()
    (source / "LIBERO-plus").mkdir(parents=True)
    (source / "LIBERO-plus/asset").write_text("asset")
    (source / "venv_snapshots").mkdir()
    (source / "venv/bin").mkdir(parents=True)
    (source / "venv/bin/python").write_text("python")
    with tarfile.open(source / "venv_snapshots/venv.tar.gz", "w:gz") as tar:
        tar.add(source / "venv", arcname="venv")
    job = {"python": str(shm / "venv/bin/python"), "extra_args": ["--benchmark", "liberoplus"]}
    batch.recover(job)
    assert Path(job["python"]).read_text() == "python"
    assert (shm / "LIBERO-plus").is_symlink()
    assert (shm / "LIBERO-plus/asset").read_text() == "asset"
    (source / "LIBERO").mkdir()
    monkeypatch.setenv("PYTHONPATH", "original")
    assert batch.worker_env(job)["PYTHONPATH"] == "original"
    assert batch.worker_env(dict(job, extra_args=[]))["PYTHONPATH"] == f"{source / 'LIBERO'}:original"
    Path(job["python"]).write_text("existing")
    batch.recover(job)
    assert Path(job["python"]).read_text() == "existing"


def test_final_method_records_once_and_recording_failure_is_nonfatal(tmp_path, monkeypatch, capsys):
    queue = BatchQueue(tmp_path)
    job = batch.v7_expansion()[2]
    job["methods"] = ["fp16", "rtn"]
    queue.enqueue([job])
    state = queue.read()
    state.update(supervisor_pid=os.getpid(), status="running")
    queue.save(state)
    events = []
    monkeypatch.setattr(batch.signal, "signal", lambda *args: None)
    monkeypatch.setattr("embodiq.batch._alive", lambda pid: True)
    monkeypatch.setattr(batch, "evaluate_method", lambda q, j, method, lease: events.append(method))

    def record(commands, q, lease):
        (cmd, env), = commands
        assert env["EMBODIQ_SUPERVISED_REPLAY"] == "1"
        assert queue.read()["jobs"][0]["completed_methods"] == job["methods"]
        assert cmd == [sys.executable, str(ROOT / "tools/record_paired_replays.py"),
                       "--results-dir", str(queue.root), "--report", str(queue.resolve(job["report_json"])),
                       "--max-episodes", "2"]
        events.append("record")
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(batch, "run_processes", record)
    assert batch.supervise(queue) == 0
    assert events == ["fp16", "rtn", "record"] and "ffmpeg failed" in capsys.readouterr().err
    assert queue.read()["status"] == queue.read()["jobs"][0]["status"] == "complete"


# A real child interpreter using the same argument handling, checkpointing, and aggregation.
WORKER = """
import argparse, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'src'))
from embodiq import quant_eval as shared
from embodiq.core.types import EpisodeRecord, EpisodeStatus, GripperConvention, PolicySpec
from embodiq.core.result import TaskResult

parser = argparse.ArgumentParser()
shared.add_arguments(parser, trials=2)
parser.add_argument('--suite')
parser.set_defaults(model='pi0_fast', benchmark='libero')
args = parser.parse_args()
assert not any(k.lower().endswith('_proxy') for k in os.environ)
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','TORCHDYNAMO_DISABLE'):
    assert os.environ[name] == '1'
assert os.environ['VK_ICD_FILENAMES'] == '/etc/vulkan/icd.d/nvidia_icd.json'

def evaluate(args, tasks):
    root = args.stop_file.parent
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert args.gpu_label == gpu and list(tasks) == [gpu]
    if (root / 'fail').exists() and gpu == 0:
        sys.exit(5)
    for tid, checkpoint in tasks.items():
        spec = PolicySpec(args.model, args.model, args.checkpoint, ('agentview',), 256, False, 1, 1,
                          GripperConvention.ENV_NATIVE, 'float32', quant_id=args.quant)
        result = TaskResult(args.suite, tid, 'lift', spec, 'test',
                            {'num_trials_per_task': args.trials, 'seed_base': args.seed}, gpu,
                            quant={'method': args.quant})
        def episode(i):
            deadline = time.time() + 30
            while i == 1 and (root / ('hold_' + args.quant)).exists():
                shared.check_stop(args.stop_file)
                assert time.time() < deadline
                time.sleep(.03)
            with (root / f'{args.quant}-{gpu}.log').open('a') as log:
                print(i, file=log)
            return EpisodeRecord(i, EpisodeStatus.SUCCESS, 1, 1, args.seed+i, [.01],
                                 aux={'initial_state_sha256': str(i)})
        shared.run_episodes(args, result, checkpoint, episode)

if args.aggregate_report:
    shared.aggregate(args)
else:
    shared.run_pending(args, [int(args.tasks)], evaluate)
"""


@pytest.fixture
def cpu_queue(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("HTTP_PROXY", "test")
    monkeypatch.setenv("https_proxy", "test")
    runner = tmp_path / "worker.py"
    runner.write_text(WORKER)
    job = batch.v7_expansion()[1]
    job.update(runner=str(runner), python=sys.executable, tasks_g0="0", tasks_g1="1", extra_args=[],
               checkpoint="cpu-test", methods=["fp16", "rtn"], trials=2,
               out_dir="results/paired", report_json="results/paired.json")
    queue = BatchQueue(tmp_path / "results")
    queue.enqueue([job])
    yield queue
    if queue.status()["supervisor_alive"]:
        queue.pause()
        wait_until(lambda: not queue.status()["supervisor_alive"])


def test_batch_endpoints_and_dual_gpu_pause_resume(http, app, cpu_queue):
    q = cpu_queue
    app._results_root = q.root
    assert http("/api/batch")[1]["status"] == "idle"
    assert http("/api/batch/resume", {}, {"X-Embodiq-Token": ""})[0] == 403
    assert http("/api/batch/resume", {"runner": "other"})[0] == 400
    assert http("/api/batch/enqueue", {})[0] == 404
    assert http("/api/batch/pause")[0] == 404
    assert http("/api/plugins", {"name": "batch_queue.json", "content": "{}"})[0] == 400
    assert http("/api/reports/batch_queue/delete", {"confirm": "batch_queue"})[0] == 400
    assert http("/api/diagnostics")[1]["reports"] == []
    for m in ("fp16", "rtn"):
        (q.root / f"hold_{m}").touch()
    code, running = http("/api/batch/resume", {})
    assert code == 200 and running["supervisor_alive"] and running["status"] == "running"
    assert http("/api/batch/resume", {})[1]["supervisor_pid"] == running["supervisor_pid"]
    wait_until(lambda: q.status()["jobs"][0]["progress"]["episodes_done"] == 2)
    assert http("/api/batch/pause", {})[1]["status"] == "paused"
    wait_until(lambda: not q.status()["supervisor_alive"])
    assert q.stop.exists() and not (q.root / "paired.json").exists()
    paused = http("/api/batch")[1]["jobs"][0]
    assert paused["progress"]["partial_tasks"] == {"0": 1, "1": 1}
    assert not paused["completed_methods"]
    (q.root / "hold_fp16").unlink()
    assert http("/api/batch/resume", {})[1]["status"] == "running"
    assert not q.stop.exists()
    wait_until(lambda: q.status()["jobs"][0]["completed_methods"] == ["fp16"])
    assert list(read(q.root / "paired.json")["groups"]) == ["fp16"]
    assert http("/api/leaderboard")[1]["reports"][0]["n_entries"] == 1
    (q.root / "hold_rtn").unlink()
    wait_until(lambda: q.status()["status"] == "complete")
    assert http("/api/leaderboard")[1]["reports"][0]["n_entries"] == 2
    assert read(q.root / "paired.json")["paired_comparisons"]["rtn"]["n"] == 4
    assert not q.resume()["supervisor_alive"]
    for method in ("fp16", "rtn"):
        for gpu in (0, 1):
            assert (q.root / f"{method}-{gpu}.log").read_text().splitlines() == ["0", "1"]


def test_supervisor_crash_with_live_workers(cpu_queue):
    q = cpu_queue
    hold = q.root / "hold_fp16"
    hold.touch()
    with ThreadPoolExecutor(max_workers=3) as pool:
        pid, = {state["supervisor_pid"] for state in pool.map(lambda _: q.resume(), range(3))}
    wait_until(lambda: q.status()["jobs"][0]["progress"]["episodes_done"] == 2)
    os.kill(pid, signal.SIGKILL)
    wait_until(lambda: q.status()["status"] == "interrupted")
    assert q.resume()["supervisor_pid"] != pid
    hold.unlink()
    wait_until(lambda: q.status()["status"] == "complete")
    for gpu in (0, 1):
        assert (q.root / f"fp16-{gpu}.log").read_text().splitlines() == ["0", "1"]


def test_worker_failure_never_publishes_a_method(cpu_queue):
    q = cpu_queue
    (q.root / "fail").touch()
    q.resume()
    wait_until(lambda: q.status()["status"] == "partial")
    assert q.read()["jobs"][0]["status"] == "interrupted"
    assert q.read()["jobs"][0]["current_method"] == "fp16"
    assert "exit status 5" in q.read()["jobs"][0]["error"]
    assert not (q.root / "paired.json").exists()
    assert not q.read()["jobs"][0]["completed_methods"] and q.read()["error"]


def _concurrent_specs(queue, count):
    template = queue.read()["jobs"][0]
    return [dict(template, id=f"job{i}", out_dir=f"results/run{i}", report_json=f"results/run{i}.json",
                 methods=["fp16"]) for i in range(count)]


def test_six_live_workers_pause_and_resume_with_limits(cpu_queue, monkeypatch):
    queue = cpu_queue
    jobs = _concurrent_specs(queue, 4)
    queue.enqueue(jobs, reset=True)
    hold = queue.root / "hold_fp16"
    hold.touch()
    monkeypatch.setenv("EMBODIQ_MAX_PARALLEL_JOBS", "2")
    assert cli(queue.root, "resume", "--max-parallel-jobs", "3")["max_parallel_jobs"] == 3
    wait_until(lambda: len(queue.status()["workers"]) == 6)
    running = queue.status()
    assert running["active_jobs"] == ["job0", "job1", "job2"]
    assert len({w["pid"] for w in running["workers"]}) == 6
    for gpu in (0, 1):
        assert {w["job_id"] for w in running["workers"] if w["gpu"] == gpu} == set(running["active_jobs"])
    with pytest.raises(ValueError, match="Pause"):
        queue.enqueue(jobs, reset=True)
    wait_until(lambda: all(j["progress"]["episodes_done"] == 2 for j in queue.status()["jobs"][:3]))
    os.kill(running["supervisor_pid"], signal.SIGTERM)
    wait_until(lambda: not queue.status()["supervisor_alive"])
    paused = queue.status()
    assert paused["status"] == "paused" and paused["workers"] == []
    assert [j["status"] for j in paused["jobs"]] == ["paused"] * 3 + ["idle"]
    assert queue.resume()["max_parallel_jobs"] == 2
    wait_until(lambda: len(queue.status()["workers"]) == 4)
    hold.unlink()
    wait_until(lambda: queue.status()["status"] == "complete", timeout=60)
    assert all(j["completed_methods"] == ["fp16"] for j in queue.read()["jobs"])
    for gpu in (0, 1):
        assert sorted((queue.root / f"fp16-{gpu}.log").read_text().splitlines()) == ["0"] * 4 + ["1"] * 4


@pytest.mark.parametrize("failure", [OSError("bad interpreter"), RuntimeError("no tasks"),
                                     subprocess.CalledProcessError(13, ["eval"])])
def test_fault_is_local_and_retry_is_explicit(tmp_path, monkeypatch, failure):
    queue = BatchQueue(tmp_path)
    queue.enqueue([batch.v7_expansion()[0]])
    queue.enqueue(_concurrent_specs(queue, 5), reset=True)
    monkeypatch.setattr(batch.signal, "signal", lambda *args: None)
    monkeypatch.setattr("embodiq.batch._alive", lambda pid: True)
    monkeypatch.setattr(batch, "_free_gib", lambda: 80)
    monkeypatch.setattr(batch, "run_processes", lambda *args: None)
    first_group = threading.Barrier(3, timeout=5)
    calls = []

    def run(q, job, method, lease):
        # A barrier here would time out if the state lock serialized evaluations.
        with q.locked() as state:
            assert state["status"] == "running"
            calls.append(job["id"])
        if job["id"] in {"job0", "job1", "job2"}:
            first_group.wait()
        if job["id"] == "job1":
            raise failure

    def supervise_once():
        with queue.locked() as state:
            state.update(status="running", supervisor_pid=os.getpid())
            state.pop("error", None)
            queue.save(state)
        return batch.supervise(queue)

    monkeypatch.setattr(batch, "evaluate_method", run)
    assert supervise_once() == 1
    state = queue.read()
    assert sorted(calls) == [f"job{i}" for i in range(5)]
    assert state["status"] == "partial" and "job1" in state["error"]
    assert [j["status"] for j in state["jobs"]] == ["complete", "interrupted"] + ["complete"] * 3
    failed = state["jobs"][1]
    assert failed["error"] == str(failure) and failed["current_method"] == "fp16"
    assert failed["completed_methods"] == []
    monkeypatch.setattr(batch, "evaluate_method", lambda q, j, m, lease: calls.append(j["id"]))
    assert supervise_once() == 0
    assert calls.count("job1") == 2 and len(calls) == 6
    assert queue.read()["status"] == "complete" and "error" not in queue.read()["jobs"][1]


def test_admission_accounts_for_pending_allocations_and_output_conflicts(monkeypatch):
    monkeypatch.delenv("EMBODIQ_MAX_PARALLEL_JOBS", raising=False)
    assert batch.parallel_limit() == 3
    with pytest.raises(ValueError):
        batch.parallel_limit(0)
    small, other, medium, heavy, spatial = batch.v7_expansion()[:5]
    another = dict(heavy, id="other7b", out_dir="other", report_json="other.json")
    assert list(batch._admit([heavy, another, medium, spatial, small], [], 3, 80)) == [heavy, medium, spatial]
    assert list(batch._admit([medium, small, other], [heavy], 2, 15)) == [small]
    assert list(batch._admit([another, medium, spatial], [heavy], 2, 3)) == []
    assert list(batch._admit([dict(small, id="duplicate"), other], [small], 2, 80)) == [other]


def test_stop_file_only_stops_running_jobs(cpu_queue):
    queue = cpu_queue
    queue.enqueue(_concurrent_specs(queue, 3), reset=True)
    (queue.root / "hold_fp16").touch()
    cli(queue.root, "--max-parallel-jobs", "2", "resume")
    wait_until(lambda: len(queue.status()["workers"]) == 4)
    queue.stop.touch()
    wait_until(lambda: not queue.status()["supervisor_alive"])
    state = queue.status()
    assert not state["workers"] and state["status"] == "paused"
    assert [j["status"] for j in state["jobs"]] == ["paused", "paused", "idle"]
    assert all("error" not in j for j in state["jobs"])
