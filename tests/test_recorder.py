"""Diagnostic recording: what is kept, what it contains, and that it replays."""

from __future__ import annotations

import imageio
import numpy as np
import pytest

from embodiq.core.protocol import PROTOCOLS
from embodiq.core.recorder import EpisodeRecorder, view_frame
from embodiq.core.rollout import run_episode
from embodiq.core.types import EpisodeStatus
from test_rollout_error_surfacing import KW, FakeEnv, FakePolicy


class StatefulEnv(FakeEnv):
    """FakeEnv with a MuJoCo-like flattened state and a wrist camera."""

    def _obs(self):
        o = super()._obs()
        o["agentview_image"] = np.full((256, 256, 3), self.t % 255, np.uint8)
        o["robot0_eye_in_hand_image"] = np.zeros((256, 256, 3), np.uint8)
        return o

    def get_sim_state(self):
        return np.array([self.t, 2.0 * self.t])

    def seed(self, seed): ...


# native chunking (replan=None) and 30 settle steps, which FakeEnv also counts
PROTO = PROTOCOLS["unified.v3"]
SETTLE = PROTO.num_steps_wait


def run(tmp_path, mode, *, succeed_at=None, policy=None):
    rec = EpisodeRecorder(tmp_path, mode)
    env = StatefulEnv(succeed_at=None if succeed_at is None else SETTLE + succeed_at)
    return run_episode(env, policy or FakePolicy(chunk=8, replan=8),
                       **{**KW, "protocol": PROTO}, recorder=rec)


def test_failures_mode_keeps_only_failures(tmp_path):
    ok = run(tmp_path / "ok", "failures", succeed_at=5)
    assert ok.status is EpisodeStatus.SUCCESS and "recording" not in ok.aux
    assert not list((tmp_path / "ok").rglob("*.mp4")) and not list((tmp_path / "ok").rglob(".*"))
    bad = run(tmp_path / "bad", "failures")
    assert bad.status is EpisodeStatus.TIMEOUT
    r = bad.aux["recording"]
    assert r["video"] == "episodes/libero_spatial/task0/ep000.mp4" and r["status"] == "timeout"
    assert (tmp_path / "bad" / r["trace"]).is_file()


def test_trace_contents_line_up_with_the_episode(tmp_path):
    rec = run(tmp_path, "all", succeed_at=12)
    r = rec.aux["recording"]
    z = np.load(tmp_path / r["trace"])
    assert z["actions"].shape == (rec.env_steps, 7) == (12, 7)
    # one observed state before the first action, then one per step
    assert z["sim_states"].shape == (13, 2) and z["sim_states"][-1, 0] == SETTLE + 12
    assert z["proprio"].shape == (13, 8)
    assert list(z["query_t"]) == [0, 8] and list(z["num_valid"]) == [8, 8]
    assert z["chunks"].shape == (2, 8, 7) and len(z["query_latency_s"]) == rec.n_queries
    # the episode start, which is what exact replay re-runs
    assert z["settle_steps"] == SETTLE and z["seed"] == PROTO.episode_seed(0, 0)
    assert list(z["settle_action"]) == KW["dummy_action"] and z["initial_state"].shape == (1,)
    video = imageio.get_reader(tmp_path / r["video"])
    frames = [f for f in video]
    assert len(frames) == r["n_frames"] == 13
    assert frames[0].shape == (256, 512, 3)  # agentview | wrist


def test_policy_error_is_recorded_as_a_failure(tmp_path):
    rec = run(tmp_path, "failures", policy=FakePolicy(raise_on=3))
    assert rec.status is EpisodeStatus.POLICY_ERROR
    assert rec.aux["recording"]["status"] == "policy_error"


def test_fatal_error_aborts_and_leaves_no_partial_files(tmp_path):
    class OOM(RuntimeError):
        pass
    OOM.__name__ = "OutOfMemoryError"
    with pytest.raises(RuntimeError):
        run(tmp_path, "all", policy=FakePolicy(raise_on=2, exc=OOM("x")))
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_off_mode_is_a_no_op(tmp_path):
    rec = run(tmp_path, "off")
    assert "recording" not in rec.aux and not list(tmp_path.rglob("*"))


def test_view_frame_is_upright_and_side_by_side():
    a = np.zeros((4, 4, 3), np.uint8)
    a[0, 0] = 255  # top-left in raw robosuite = bottom-right upright
    frame = view_frame({"agentview_image": a, "robot0_eye_in_hand_image": a})
    assert frame.shape == (4, 8, 3) and frame[3, 3, 0] == 255 and frame[3, 7, 0] == 255
    assert view_frame({"agentview_image": a}).shape == (4, 4, 3)


def test_unknown_mode_rejected(tmp_path):
    with pytest.raises(ValueError):
        EpisodeRecorder(tmp_path, "sometimes")
