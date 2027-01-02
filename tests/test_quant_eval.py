"""Pairing and calibration guarantees shared by the standalone GPU runners."""
from contextlib import nullcontext
import errno
import json
import sys
from types import SimpleNamespace

import pytest

from embodiq import quant_eval as qe
from embodiq.batch import BatchQueue
from embodiq.runner import _atomic


def test_busy_checkpoint_retries_without_disturbing_previous_file(tmp_path, monkeypatch):
    target = tmp_path / "checkpoint.json"
    qe._atomic(target, {"episodes": [0]})
    sleeps = []

    def busy(path, data):
        assert json.loads(path.read_text()) == {"episodes": [0]}
        if len(sleeps) < 3:
            raise OSError(errno.EBUSY, "Device or resource busy")
        _atomic(path, data)

    monkeypatch.setattr(qe, "_write_once", busy)
    monkeypatch.setattr(qe, "sleep", sleeps.append)
    qe._atomic(target, {"episodes": [0, 1]})
    assert sleeps == [.05, .1, .2]
    assert json.loads(target.read_text()) == {"episodes": [0, 1]}

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left")

    monkeypatch.setattr(qe, "_write_once", full)
    with pytest.raises(OSError, match="No space"):
        qe._atomic(target, {"episodes": []})
    assert len(sleeps) == 3


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("shape", [(1, 256), (26, 256), (2, 3, 256)])
def test_ten_methods_calibrate_real_layers(dtype, shape):
    torch = pytest.importorskip("torch")
    torch.manual_seed(4)
    dtype = getattr(torch, dtype)
    x = torch.randn(*shape, dtype=dtype)
    classes = ("Linear", "FP8Linear", "SmoothQuantLinear", "QuantVLALinear", "QVLALinear",
               "EaqVLALinear", "QuaRotLinear", "NF4Linear", "HQQLinear", "RTNLinear")
    assert len(qe.METHODS) == len(classes)
    for method, name in zip(qe.METHODS, classes):
        policy = torch.nn.Sequential(torch.nn.Linear(256, 256, dtype=dtype))
        original = policy(x).float()
        calls = []

        def calibrate():
            assert torch.is_inference_mode_enabled()
            calls.append(method)
            policy(x)

        assert qe.quantize(policy, method, calibrate_fn=calibrate) == int(method != "fp16")
        assert calls == ([method] if method in qe.CALIBRATED_METHODS else [])
        assert type(policy[0]).__name__ == name
        out = policy(x)
        assert out.shape == x.shape and out.dtype == dtype and torch.isfinite(out).all()
        if method == "smoothquant":
            assert policy[0].qweight.dtype == torch.int8
            assert (out.float() - original).norm() < .03 * original.norm()
            z = x.float() / policy[0].smooth_scale
            scale = z.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
            qx = (z / scale).round().clamp(-127, 127)
            ref = (qx @ policy[0].qweight.float().T) * scale * policy[0].scales + policy[0].bias
            torch.testing.assert_close(out, ref.to(dtype))


@pytest.mark.parametrize("method", sorted(qe.CALIBRATED_METHODS))
def test_calibration_failure_removes_hooks_and_does_not_substitute_fp8(method):
    torch = pytest.importorskip("torch")
    policy = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Linear(256, 256))
    with pytest.raises(ValueError, match="warmup activations"):
        qe.quantize(policy, method, calibrate_fn=lambda: None)
    with pytest.raises(RuntimeError, match="simulation failed"):
        qe.quantize(policy, method, calibrate_fn=lambda: (_ for _ in ()).throw(RuntimeError("simulation failed")))
    assert all(not layer._forward_pre_hooks and isinstance(layer, torch.nn.Linear) for layer in policy)
    assert qe.quantize(policy, method, calibrate_fn=lambda: policy[0](torch.ones(2, 256))) == 1
    assert isinstance(policy[1], torch.nn.Linear)


@pytest.fixture
def extension(tmp_path):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"fixture")
    digest = qe.checkpoint_digest(checkpoint)
    args = SimpleNamespace(out=tmp_path / "runs", suite="libero_10", benchmark="libero",
                           aggregate_report=tmp_path / "report.json")
    job = dict(id="pi05_long", model="π0.5", benchmark="LIBERO-Long", runner="tools/run_lerobot_quant_eval.py",
               python="python3", checkpoint=str(checkpoint), trials=2, methods=list(qe.METHODS), tasks_g0="0",
               tasks_g1="1", suite=args.suite, out_dir=str(args.out), report_json=str(args.aggregate_report),
               extra_args=["--model", "pi05"])

    def write(method, tid):
        calibrated = method in qe.CALIBRATED_METHODS
        protocol = {"name": "lerobot.libero", "num_trials_per_task": 2, "seed_base": 42, "replan_steps": 50}
        if calibrated:
            protocol["benchmark"] = "libero"
        doc = {"task_suite": args.suite, "task_description": "lift", "task_id": tid, "total_episodes": 2,
               "policy": {"family": "pi05", "checkpoint": str(checkpoint)}, "protocol": protocol,
               "quant": {"method": method, "checkpoint_sha256": digest,
                         "calibration_source": "closed_loop_warmup" if calibrated else "none"},
               "run": {"status": "ok", "versions": {"torch": "new" if calibrated else "legacy"}},
               "env_versions": {"numpy": "new" if calibrated else "legacy"},
               "episodes": [{"episode_idx": i, "seed": 42 + i, "status": "success", "env_steps": 10,
                             "aux": {"initial_state_sha256": f"{tid}-{i}"}, "query_latency_s": [.01]}
                            for i in range(2)]}
        path = args.out / method / args.suite / f"gpu{1 - tid}_task{tid}_results.json"
        _atomic(path, doc)
        return path

    for method in qe.METHODS:
        if method not in qe.CALIBRATED_METHODS:
            for tid in (0, 1):
                write(method, tid)
    qe.aggregate(args)
    return args, job, write


def test_import_and_extend_completed_six_method_report(tmp_path, extension):
    args, job, write = extension
    queue = BatchQueue(tmp_path)
    saved = queue.enqueue([job], reset=True)["jobs"][0]
    assert saved["completed_methods"] == ["fp16", "fp8", "quarot", "nf4", "hqq", "rtn"]
    assert saved["progress"]["method"] == "smoothquant"
    for method in qe.CALIBRATED_METHODS:
        for tid in (0, 1):
            write(method, tid)
    qe.aggregate(args)
    report = json.loads(args.aggregate_report.read_text())
    assert len(report["groups"]) == 10 and len(report["episode_rows"]) == 40
    assert all(p["n"] == 4 and p["validation"]["status"] == "VALID"
               for p in report["paired_comparisons"].values())
    assert queue.enqueue([job], reset=True)["jobs"][0]["status"] == "complete"
    # A missing task and then a quarantined report must never be treated as published.
    write("fp8", 0).unlink()
    imported = queue.enqueue([job], reset=True)["jobs"][0]
    assert len(imported["completed_methods"]) == 9 and imported["progress"]["method"] == "fp8"
    args.aggregate_report.rename(tmp_path / "quarantine.json")
    assert not queue.enqueue([job], reset=True)["jobs"][0]["completed_methods"]


@pytest.mark.parametrize("field", ["seed", "initial_state_sha256", "category", "env_id", "replan_steps",
                                   "checkpoint_sha256", "family", "task_suite", "partial", "missing_task"])
def test_reject_incompatible_arm_before_publishing(extension, field):
    args, _, write = extension
    saved = args.aggregate_report.read_bytes()
    path = write("eaqvla", 0)  # alphabetically before fp16
    doc = json.loads(path.read_text())
    if field != "missing_task":
        write("eaqvla", 1)
    if field == "seed":
        doc["episodes"][0][field] += 1
    elif field == "category":
        doc["episodes"][0]["aux"]["liberoplus"] = {"category": "Light Conditions"}
    elif field in ("initial_state_sha256", "env_id"):
        doc["episodes"][0]["aux"][field] = "changed"
    elif field == "replan_steps":
        doc["protocol"][field] = 8
    elif field == "checkpoint_sha256":
        doc["quant"][field] = "different"
    elif field == "family":
        doc["policy"][field] = "pi0"
    elif field == "task_suite":
        doc[field] = "libero_goal"
    elif field == "partial":
        doc[field] = True
    _atomic(path, doc)
    with pytest.raises(ValueError):
        qe.aggregate(args)
    assert args.aggregate_report.read_bytes() == saved


def test_resume_preserves_original_warmup_task(extension):
    args, job, write = extension
    write("smoothquant", 0)
    args.out /= "smoothquant"
    args.model, args.checkpoint, args.seed = "pi05", job["checkpoint"], 42
    args.trials, args.gpu_label, args.quant, args.stop_file = 2, 0, "smoothquant", None
    observed = []
    qe.run_pending(args, [0, 1], lambda opts, todo: observed.append((opts.calibration_task_id, list(todo))))
    assert observed == [(0, [1])]


def test_legacy_pi_camera_warning_is_independent_of_simulator_pairing(extension):
    args, _, write = extension
    for tid in (0, 1):
        path = write("smoothquant", tid)
        doc = json.loads(path.read_text())
        doc["policy"]["extra"] = {"empty_camera_handling": "policy_mask"}
        doc["quant"]["calibration_task_id"] = tid
        _atomic(path, doc)
    qe.aggregate(args)
    report = json.loads(args.aggregate_report.read_text())
    arm = report["groups"]["smoothquant"]
    assert arm["calibration_task_ids"] == [0, 1]
    assert arm["empty_camera_handling"] == "policy_mask"
    validation = report["paired_comparisons"]["smoothquant"]["validation"]
    assert validation["status"] == "VALID" and any("camera" in w for w in validation["warnings"])


def test_pi_local_load_restores_declared_alias_only(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    (tmp_path / "model.safetensors").touch()
    args = SimpleNamespace(model="pi05", checkpoint=str(tmp_path))

    class Model(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = torch.nn.Module()
            self.model.embed = torch.nn.Embedding(2, 3)
            self.model.head = torch.nn.Linear(3, 2, bias=False)

        def _fix_pytorch_state_dict_keys(self, weights, config):
            return weights

    aliases = {"model.embed.weight": "model.head.weight"}
    weight = torch.arange(6.0).reshape(2, 3)
    source = SimpleNamespace(keys=lambda: ["head.weight"], get_tensor=lambda k: weight, metadata=lambda: aliases)
    config = SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(type="pi05"))
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies", SimpleNamespace(PreTrainedConfig=config))
    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=lambda *a, **k: nullcontext(source)))
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", SimpleNamespace(no_init_weights=nullcontext))
    policy = qe.load_lerobot_policy(Model, args)
    assert torch.equal(policy.model.embed.weight, weight) and torch.equal(policy.model.head.weight, weight)
    aliases.clear()
    with pytest.raises(RuntimeError, match="Missing key"):
        qe.load_lerobot_policy(Model, args)


def test_multi_suite_reports_populate_the_four_suite_mean(tmp_path, extension):
    from embodiq.core.leaderboard import build_leaderboard

    args, _, write = extension
    for method in qe.CALIBRATED_METHODS:
        for tid in (0, 1):
            write(method, tid)
    root = tmp_path / "leaderboard"
    for suite in ("libero_10", "libero_spatial", "libero_object", "libero_goal"):
        args.suite = suite
        if suite != "libero_10":
            for method in qe.METHODS:
                for tid in (0, 1):
                    write(method, tid)
        args.aggregate_report = root / f"closed_loop_pi05_{suite}_v1.json"
        qe.aggregate(args)
    board = build_leaderboard(root)
    assert not board["errors"]
    tab = next(t for t in board["suite_catalog"]["tabs"] if t["id"] == "libero")
    assert len(tab["rows"]) == 10
    for row in tab["rows"]:
        assert row["primary_label"] == "全 40 任务均值" and row["primary_n"] == 16
        assert set(row["suite_scores"]) == {"libero_10", "libero_spatial", "libero_object", "libero_goal"}
