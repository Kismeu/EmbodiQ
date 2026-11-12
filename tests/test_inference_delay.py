"""Inference time in the closed loop (core.rollout.InferenceDelay)."""
from __future__ import annotations

import numpy as np
import pytest

from embodiq.core.protocol import PROTOCOLS
from embodiq.core.rollout import InferenceDelay, run_episode
from embodiq.core.types import ActionChunk, EpisodeStatus, MemoryReport, Observation, Policy
from test_rollout_error_surfacing import FakeEnv, _spec


class Numbered(Policy):
    """Query q returns a chunk whose row i is the action [q, i, 0, 0, 0, 0, gripper]."""

    def __init__(self, chunk, replan, gripper=1.0):
        self.spec = _spec(chunk, replan)
        self.q, self.gripper, self.seen_t = 0, gripper, []

    def load(self): ...
    def reset(self, **kw): self.q = 0
    def memory_footprint(self): return MemoryReport()

    def act(self, obs: Observation) -> ActionChunk:
        self.q += 1
        self.seen_t.append(obs.t)
        a = np.zeros((self.spec.chunk_size, 7), np.float32)
        a[:, 0], a[:, 1], a[:, 6] = self.q, np.arange(self.spec.chunk_size), self.gripper
        return ActionChunk(actions=a, num_valid=self.spec.chunk_size)


class Logged(FakeEnv):
    def __init__(self, succeed_at=None):
        super().__init__(succeed_at)
        self.actions = []

    def seed(self, s):
        return None

    def step(self, a):
        self.actions.append(list(a))
        return super().step(a)


PROTO = PROTOCOLS["unified.v3"]
KW = dict(protocol=PROTO, suite="libero_spatial", task_id=0, episode_idx=0, initial_state=np.zeros(1),
          task_description="t", dummy_action=[0, 0, 0, 0, 0, 0, -1])


def run(policy, delay, succeed_at=None):
    env = Logged(succeed_at)
    rec = run_episode(env, policy, **KW, delay=delay)
    settle = PROTO.num_steps_wait
    return rec, [(a[0], a[1], a[6]) for a in env.actions[settle:]]


def test_steps_follow_from_latency_and_control_rate():
    assert InferenceDelay.from_ms("async", 180).steps == 4          # 180 ms at 20 Hz
    assert InferenceDelay.from_ms("async", 50).steps == 1
    assert InferenceDelay.from_ms("async", 0).steps == 0 and not InferenceDelay.from_ms("async", 0).active
    assert InferenceDelay.from_ms("none", 500).steps == 0
    with pytest.raises(ValueError):
        InferenceDelay(mode="sometimes")


def test_no_delay_is_the_usual_loop():
    a = run(Numbered(8, 4), None)
    b = run(Numbered(8, 4), InferenceDelay.from_ms("async", 0))
    assert a[1] == b[1] and a[0].env_steps == b[0].env_steps
    assert a[1][:5] == [(1, 0, 1), (1, 1, 1), (1, 2, 1), (1, 3, 1), (2, 0, 1)]


def test_blocking_holds_still_while_the_model_computes():
    rec, actions = run(Numbered(8, 4), InferenceDelay(mode="blocking", steps=2, ms=100))
    # hold (gripper -1 before any command), 4 actions of chunk 1, hold with its gripper, chunk 2 ...
    assert actions[:8] == [(0, 0, -1), (0, 0, -1), (1, 0, 1), (1, 1, 1), (1, 2, 1), (1, 3, 1), (0, 0, 1), (0, 0, 1)]
    assert rec.env_steps == PROTO.steps_for("libero_spatial")         # waiting counts against the budget
    assert rec.aux["inference_delay"]["held_steps"] > 0 and rec.aux["inference_delay"]["skipped_actions"] == 0


def test_async_runs_the_old_chunk_and_skips_the_stale_start_of_the_new_one():
    policy = Numbered(8, 4)
    rec, actions = run(policy, InferenceDelay(mode="async", steps=2, ms=100))
    # chunk 1 arrives after 2 held steps, its rows 0-1 are stale: rows 2-5 run;
    # chunk 2 is computed while rows 6-7 of chunk 1 run, then its rows 2-5 run
    assert actions[:12] == [(0, 0, -1), (0, 0, -1), (1, 2, 1), (1, 3, 1), (1, 4, 1), (1, 5, 1),
                            (1, 6, 1), (1, 7, 1), (2, 2, 1), (2, 3, 1), (2, 4, 1), (2, 5, 1)]
    assert policy.seen_t[:3] == [0, 6, 12]           # each query sees the state when it was issued
    assert rec.aux["inference_delay"]["held_steps"] == 2


def test_one_action_policies_act_on_an_old_observation():
    policy = Numbered(1, 1)
    rec, actions = run(policy, InferenceDelay(mode="async", steps=3, ms=150))
    assert actions[:8] == [(0, 0, -1)] * 3 + [(1, 0, 1)] + [(0, 0, 1)] * 3 + [(2, 0, 1)]
    assert policy.seen_t[:2] == [0, 4]


def test_success_during_a_wait_counts():
    rec, _ = run(Numbered(8, 8), InferenceDelay(mode="blocking", steps=3, ms=150), succeed_at=PROTO.num_steps_wait + 2)
    assert rec.status is EpisodeStatus.SUCCESS and rec.env_steps == 2
