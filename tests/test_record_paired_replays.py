"""CPU integration checks for selecting, re-running and publishing visual pairs."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodiq.core.leaderboard import build_leaderboard, build_report
from embodiq.core.replay_capture import RolloutCapture, _frame_pose, turn_stride
from embodiq.core.replays import FEATURED_REPORT, replay_manifest
from embodiq.core.types import EpisodeRecord, EpisodeStatus
from embodiq.pipeline import ROOT
from embodiq.runner import _atomic

sys.path.insert(0, str(ROOT / "tools"))
import record_paired_replays as recorder


def paired():
    samples, outcomes = [], {"fp16": {}, "rtn": {}, "nf4": {}}
    for i, (row, steps, fp, quant) in enumerate([
        ("light", 21, True, False), ("light", 20, True, False), ("camera", 50, True, False),
        ("layout", 3, False, True), ("noise", 4, True, True), ("other", 2, False, False),
    ]):
        sid = f"libero_10:t{i}:e0"
        samples.append(dict(sample_id=sid, task_id=i, episode_idx=0, row_key=row))
        for mid, ok in (("fp16", fp), ("rtn", fp), ("nf4", quant)):
            outcomes[mid][sid] = {"ok": ok, "steps": steps}
    return dict(entries=[dict(method_id=m, is_baseline=m == "fp16") for m in outcomes],
                episodes_manifest=samples, method_outcomes=outcomes)


def test_selection_prefers_distinct_short_regressions_and_paired_topups():
    report = paired()
    fp, quant, selected = recorder.select_showcase_episodes(report)
    assert (fp, quant) == ("fp16", "nf4")
    assert [e["task_id"] for e in selected] == [1, 2]
    _, _, selected = recorder.select_showcase_episodes(report, 9)
    assert [e["task_id"] for e in selected] == [1, 2, 0, 3, 4]
    report["method_outcomes"]["rtn"]["libero_10:t2:e0"]["ok"] = False
    _, quant, selected = recorder.select_showcase_episodes(report, 1)
    assert quant == "rtn" and selected[0]["task_id"] == 2
    assert recorder.select_showcase_episodes(report, 1, "nf4")[2][0]["task_id"] == 1
    del report["method_outcomes"]["nf4"]
    del report["method_outcomes"]["rtn"]["libero_10:t2:e0"]
    _, quant, selected = recorder.select_showcase_episodes(report)
    assert quant == "rtn" and [e["task_id"] for e in selected] == [4, 1]
    report["method_outcomes"]["fp8"] = report["method_outcomes"].pop("rtn")
    assert recorder.select_showcase_episodes(report)[1] == "fp8"
    assert recorder.select_showcase_episodes(report, quant="missing")[2] == []


def test_featured_and_rtn_aliases():
    root = ROOT / "results"
    info = next(r for r in build_leaderboard(root)["reports"] if r["report_id"] == FEATURED_REPORT)
    assert info["has_replays"] and info["replay_count"] == 5
    report = build_report(FEATURED_REPORT, root)
    sid = "libero_10:t3:e6"
    assert report["method_outcomes"]["fp16"][sid]["video"].endswith("006_fp16.mp4")
    assert report["method_outcomes"]["rtn_uniform"][sid]["video"].endswith("006_rtn.mp4")
    assert "video" not in report["method_outcomes"]["fp8"][sid]


def test_maniskill_preserves_model_contract_and_horizon(tmp_path):
    report = dict(raw={"model": "openvla-7b", "protocol": {"max_steps": 80}},
                  entries=[dict(model_family="openvla", benchmark="ManiSkill3", task_set="tabletop_4tasks")])
    args = recorder._runner_args(report, tmp_path / "closed_loop_mani.json", "fp16")
    assert (args.model, args.benchmark, args.max_steps) == ("openvla-7b", "maniskill3", 80)


@pytest.mark.parametrize("method,stored", [("rtn_uniform", "rtn"), ("rtn", "rtn_uniform"),
                                            ("quarot", "QuaRot"), ("fp8", "FP8"), ("hqq", "hqq")])
def test_recorded_method_is_resolved_against_report_entries(tmp_path, method, stored):
    from embodiq.core.leaderboard import _collect_episode_records

    entries = [dict(method_id=mid, task_set="test", is_baseline=mid == "fp_fp")
               for mid in (method, "fp_fp", "nf4")]
    rows = [dict(task_id=3, episode_idx=6, init_sha="same", success=False, method=e["method_id"]) for e in entries]
    videos = [dict(task_id=3, episode_idx=6, quant_method=stored, fp16_video="a.mp4", quant_video="b.mp4")]
    _, outcomes, _ = _collect_episode_records("example", tmp_path, entries, videos, episode_rows=rows)
    assert outcomes["fp_fp"]["test:t3:e6"]["video"] == "a.mp4"
    assert outcomes[method]["test:t3:e6"]["video"] == "b.mp4"
    assert "video" not in outcomes["nf4"]["test:t3:e6"]


def test_frame_and_pose_layouts(monkeypatch):
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    quat = [0, 0, np.sqrt(.5), np.sqrt(.5)]
    pos = [1, .5, -.5]
    fingers = [-.01, .02]
    lib = dict(agentview_image=image, robot0_eye_in_hand_image=image + 50,
               robot0_eef_pos=pos, robot0_eef_quat=quat, robot0_gripper_qpos=fingers)
    for name in ("libero", "liberoplus"):
        rgb, pose = _frame_pose(name, None, lib)
        np.testing.assert_array_equal(rgb, np.concatenate([image[::-1, ::-1], image[::-1, ::-1] + 50], axis=1))
        np.testing.assert_allclose(pose, [100, 50, -50, 0, 0, np.pi / 2, 3])
    obs = {"video.robot0_agentview_left": image, "video.robot0_eye_in_hand": image + 50,
           "video.robot0_agentview_right": image + 100, "state.end_effector_position_relative": pos,
           "state.end_effector_rotation_relative": quat, "state.gripper_qpos": fingers}
    rgb, robot = _frame_pose("robocasa", None, obs)
    np.testing.assert_array_equal(rgb, np.concatenate([image, image + 50, image + 100], axis=1))
    np.testing.assert_allclose(robot, pose)
    wxyz = np.roll(quat, 1)
    tcp = SimpleNamespace(pose=SimpleNamespace(p=np.array([pos]), q=wxyz[None]))
    agent = SimpleNamespace(tcp=tcp, robot=SimpleNamespace(get_qpos=lambda: np.array([[1, 2, *fingers]])))
    env = SimpleNamespace(unwrapped=SimpleNamespace(agent=agent))
    np.testing.assert_allclose(_frame_pose("maniskill3", env, image)[1], pose)
    monkeypatch.setitem(sys.modules, "simpler_env.utils.env.observation_utils",
                        SimpleNamespace(get_image_from_maniskill2_obs_dict=lambda env, obs: image))
    agent = {"eef_pos": np.r_[pos, wxyz], "gripper_qpos": fingers}
    np.testing.assert_allclose(_frame_pose("simpler", None, {"agent": agent})[1], pose)


@pytest.mark.parametrize("replan,stride", [(1, 5), (2, 2), (8, 8), (20, 20), (50, 10)])
def test_turn_boundaries_and_query_timing(tmp_path, replan, stride):
    assert turn_stride(replan) == stride
    capture = RolloutCapture(tmp_path / "test.mp4", "robocasa", replan)
    steps = 57
    capture.poses = [np.array([i, 0, 0, 0, 0, i * .01, 3]) for i in range(steps + 1)]
    capture.commands = ["OPEN"] * (steps - 1) + ["CLOSE"]
    queries = list(range(0, steps, replan))
    record = EpisodeRecord(0, EpisodeStatus.SUCCESS, steps, len(queries), 42, [.002] * len(queries))
    track = capture.telemetry(record)
    turns = track["turns"]
    assert turns[0]["step_start"] == 0 and turns[-1]["step_end"] == steps - 1
    assert sum(t["n_steps"] for t in turns) == steps
    assert turns[-1]["after"]["xyz_cm"] == [57, 0, 0] and turns[-1]["gripper_cmd"] == "CLOSE"
    for i, t in enumerate(turns):
        assert (t["turn"], t["step_start"]) == (i + 1, i * stride)
        assert t["latency_ms"] == 2 * sum(t["step_start"] <= q <= t["step_end"] for q in queries)
        assert t["delta_xyz"] == [t["n_steps"], 0, 0]
        assert t["delta_rpy"] == [0, 0, round(t["n_steps"] * .01, 2)]


def make_report(root, rid, model="pi05", benchmark="RoboCasa"):
    sample = dict(task_id=0, episode_idx=1, task_description="close fridge", init_sha="initial")
    report = dict(schema="closed_loop_v1", status="completed", model=model, benchmark=benchmark,
                  task_suite="robocasa_single", checkpoint="fixture", seed=42, trials_per_task=2,
                  groups={"fp16": {"n": 1, "sr": 1}, "nf4": {"n": 1, "sr": 0}},
                  episode_rows=[dict(sample, method="fp16", success=True, steps=3),
                                dict(sample, method="nf4", success=False, steps=5)])
    _atomic(root / f"{rid}.json", report)


def test_automatic_dispatch_and_missing_env(tmp_path, monkeypatch, capsys):
    batch = recorder.batch
    monkeypatch.setattr(batch, "SHM", tmp_path / "shm")
    monkeypatch.setattr(batch, "ENV_ROOT", tmp_path / "emb_env")
    make_report(tmp_path, "closed_loop_pi05")
    make_report(tmp_path, "closed_loop_other", "smolvla")
    argv = ["--results-dir", str(tmp_path), "--backfill", "--reports", "closed_loop_pi05", "--gpu", "1"]
    assert recorder.main(argv) == 0
    assert "[skip] closed_loop_pi05" in capsys.readouterr().out
    (batch.ENV_ROOT / "venv_snapshots").mkdir(parents=True)
    (batch.ENV_ROOT / "venv_snapshots/robocasa_venv.tar.gz").touch()
    calls = []
    monkeypatch.setattr(batch, "recover", lambda job: calls.append(job))
    monkeypatch.setattr(recorder.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    assert recorder.main(argv) == 0
    job, (cmd, kwargs) = calls
    assert job["python"] == cmd[0] == str(batch.SHM / "robocasa_venv/bin/python")
    assert "--_worker" in cmd and cmd[cmd.index("--quant") + 1] == "nf4"
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == kwargs["env"]["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert kwargs["check"]


def test_record_once_encode_and_preserve_publication_on_failure(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    rid = "closed_loop_pi05"
    make_report(tmp_path, rid)
    directory = tmp_path / "replays" / rid
    calls = []
    mismatch = False

    def load(args):
        assert args.model == "pi05" and args.quant == "fp16"
        policy = torch.nn.Sequential(torch.nn.Linear(256, 256))
        calls.append("load")

        def swap(method):
            assert method == "nf4"
            calls.append("swap")
            return recorder.shared.quantize(policy, method)

        def play(ep, capture):
            assert ep["episode_idx"] == 1
            fp = isinstance(policy[0], torch.nn.Linear)
            calls.append("fp16" if fp else "nf4")
            steps = 3 if fp else 5
            for i in range(steps + 1):
                img = np.full((9, 11, 3), 20 * i, dtype=np.uint8)
                obs = {"video.robot0_agentview_left": img, "video.robot0_agentview_right": img + 80,
                       "video.robot0_eye_in_hand": img + 40, "state.end_effector_position_relative": [i/100, 0, 0],
                       "state.end_effector_rotation_relative": [0, 0, 0, 1]}
                capture(None, obs, {"action.gripper_close": [1]} if i else None)
            status = EpisodeStatus.SUCCESS if fp else EpisodeStatus.TIMEOUT
            return EpisodeRecord(1, status, steps, steps, 43, [.003] * steps,
                                 aux={"initial_state_sha256": "wrong" if mismatch and not fp else "initial"})

        return policy, SimpleNamespace(default_replan_steps=1), play, swap

    monkeypatch.setattr(recorder, "load_runner", load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cache"))
    argv = ["--_worker", "--results-dir", str(tmp_path), "--report", rid]
    assert recorder.main(argv) == recorder.main(argv) == 0
    assert calls == ["load", "fp16", "cache", "swap", "nf4"]
    manifest = replay_manifest(tmp_path, rid)
    ep, = manifest["episodes"]
    assert ep["sample_id"] == manifest["default_sample"] == "robocasa_single:t0:e1"
    assert ep["scene"] is None and ep["quant_method"] == "nf4" and manifest["model"] == "π0.5"
    doc = json.loads((directory / ep["file"]).read_text())
    assert doc["scene_json"] is None and doc["schema"] == "embodiq/replay3d/1"
    for mid, steps in (("fp16", 3), ("nf4", 5)):
        track = doc["methods"][mid]
        path = tmp_path / track["video"].lstrip("/")
        raw = path.read_bytes()
        assert raw.index(b"moov") < raw.index(b"mdat")
        video = ffmpeg.read_frames(str(path))
        metadata = next(video)
        assert metadata["size"] == (32, 8) and metadata["fps"] == 20
        assert len(list(video)) == steps + 1
        assert track["success"] == (mid == "fp16")
        assert track["turns"][0]["gripper_cmd"] == "CLOSE"
    assert not list(directory.rglob("*.tmp.mp4"))
    original = {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    mismatch = True
    with pytest.raises(ValueError, match="Initial state mismatch"):
        recorder.main([*argv, "--force"])
    assert original == {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
