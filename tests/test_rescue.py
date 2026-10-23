"""Differential rescue: search logic, takeover mechanics and branch traces."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from embodiq.core.protocol import PROTOCOLS
from embodiq.core.recorder import EpisodeRecorder, restore, trace_actions
from embodiq.core.rescue import (diagnose, phase_at, query_boundaries, search, summarize,
                                 takeover)
from embodiq.core.rollout import run_episode
from embodiq.core.types import ActionChunk, EpisodeStatus
from test_rollout_error_surfacing import KW, FakePolicy

STALL, BREAK = 5.0, 9.0
PROTO = dataclasses.replace(PROTOCOLS["unified.v3"], num_steps_wait=2,
                            max_steps={s: 80 for s in PROTOCOLS["unified.v3"].max_steps})


class TaskEnv:
    """Done once t >= 20 with a clean action, unless a BREAK action was ever executed."""

    def __init__(self):
        self.t, self.broken, self.seeded = 0, False, None

    def _obs(self):
        return {"agentview_image": np.zeros((8, 8, 3), np.uint8), "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]), "robot0_gripper_qpos": np.zeros(2)}

    def seed(self, s): self.seeded = s
    def reset(self): self.t, self.broken = 0, False; return self._obs()
    def set_init_state(self, s): self.t, self.broken = 0, False; return self._obs()
    def get_sim_state(self): return np.array([self.t, float(self.broken)])

    def step(self, a):
        if a[0] == BREAK:
            self.broken = True
        self.t += 1
        done = not self.broken and self.t >= 2 + 20 and a[0] == 0
        return self._obs(), 0.0, done, {}


class Scripted(FakePolicy):
    """Chunks of 8; action[0] from fn(step), gripper from grip(step)."""

    def __init__(self, fn, grip=lambda t: -1.0):
        super().__init__(chunk=8, replan=8)
        self.fn, self.grip = fn, grip

    def act(self, obs):
        a = np.zeros((8, 7), np.float32)
        for i in range(8):
            a[i, 0], a[i, 6] = self.fn(obs.t + i), self.grip(obs.t + i)
        return ActionChunk(actions=a, num_valid=8)


def quantized_failure(tmp_path, fn, grip=lambda t: -1.0):
    """Record one failed episode of a scripted 'quantized' policy; return its trace dict."""
    rec = run_episode(TaskEnv(), Scripted(fn, grip), **{**KW, "protocol": PROTO},
                      recorder=EpisodeRecorder(tmp_path, "failures", video=False))
    assert rec.status is EpisodeStatus.TIMEOUT
    z = np.load(tmp_path / rec.aux["recording"]["trace"])
    return {k: z[k] for k in z.files}


def rescue(trace, rescuer, **kw):
    env = TaskEnv()
    common = dict(max_steps=80, replan=8, task_id=0, episode_idx=0, task_description="t",
                  seed=int(trace["seed"]), reseed_rngs=False)
    return search(lambda t: takeover(env, rescuer, trace, t, **common).success,
                  query_boundaries(trace), **kw)


def test_critical_point_brackets_the_breaking_action(tmp_path):
    # stalls (never finishes) and executes BREAK from step 43 onward
    trace = quantized_failure(tmp_path, lambda t: BREAK if t >= 43 else STALL)
    out = rescue(trace, Scripted(lambda t: 0.0))
    assert out["category"] == "critical_point"
    assert (out["t_star"], out["t_lost"]) == (40, 48)  # boundaries are multiples of 8
    assert out["transient"] == [] and out["monotonic_on_tested"]
    assert len(out["tried"]) <= 7  # last, coarse 40, refine 64/56/48, coarse below: 8, 0
    scan = rescue(trace, Scripted(lambda t: 0.0), mode="scan")
    assert (scan["t_star"], scan["t_lost"]) == (40, 48) and scan["monotonic_on_tested"]


def test_categories(tmp_path):
    stall = quantized_failure(tmp_path / "a", lambda t: STALL)
    assert rescue(stall, Scripted(lambda t: 0.0))["category"] == "recoverable_to_end"
    broken = quantized_failure(tmp_path / "b", lambda t: BREAK)
    out = rescue(broken, Scripted(lambda t: BREAK))
    assert out["category"] == "not_quantization_induced" and out["tried"] == [{"t": 0, "rescued": False}]


def test_takeover_keeps_the_original_budget(tmp_path):
    trace = quantized_failure(tmp_path, lambda t: STALL)
    env = TaskEnv()
    tk = takeover(env, Scripted(lambda t: STALL), trace, 72, max_steps=80, replan=8, task_id=0,
                  episode_idx=0, task_description="t", seed=1, reseed_rngs=False)
    assert tk.status == "timeout" and tk.env_steps == 80 and tk.first_executed == 8


# The outcome pattern measured on a real LIBERO episode (VLA-Adapter RTN, libero_goal task 0):
# rescuable 0-32, not 40-56, rescuable again 64-88, never from 96 on.
REAL = {t: (t <= 32 or 64 <= t <= 88) for t in range(0, 400, 8)}


def test_backward_search_finds_the_point_of_no_return_not_the_first_loss():
    boundaries = sorted(REAL)
    out = search(lambda t: REAL[t], boundaries)
    assert (out["t_star"], out["t_lost"]) == (88, 96)
    # coarse samples below t* hit 40, inside the transient window
    assert out["first_loss"] == 40 and not out["monotonic_on_tested"]
    assert out["transient"] == [[40, 40]]
    assert len(out["tried"]) <= 16  # vs 50 for an exhaustive scan
    scan = search(lambda t: REAL[t], boundaries, mode="scan")
    assert (scan["t_star"], scan["t_lost"]) == (88, 96)
    assert scan["transient"] == [[40, 56]] and len(scan["tried"]) == 50


def test_backward_search_on_other_shapes():
    outcome = {0: True, 8: True, 16: False, 24: True, 32: False}
    out = search(lambda t: outcome[t], [0, 8, 16, 24, 32])
    # 16 lies between coarse samples (32, 0) and is not probed by backward; scan sees it
    assert (out["t_star"], out["t_lost"], out["transient"]) == (24, 32, [])
    scan = search(lambda t: outcome[t], [0, 8, 16, 24, 32], mode="scan")
    assert (scan["t_star"], scan["transient"], scan["monotonic_on_tested"]) == (24, [[16, 16]], False)
    # coarse stride larger than the episode still refines to the exact boundary
    late = {t: t <= 56 for t in range(0, 80, 8)}
    out = search(lambda t: late[t], sorted(late), stride=100)
    assert (out["t_star"], out["t_lost"]) == (56, 64)
    with pytest.raises(ValueError):
        search(lambda t: True, [0, 8], mode="bisect")


def test_phase_and_diagnosis(tmp_path):
    # gripper closes at 10, reopens at 30; BREAK from 43
    grip = lambda t: 1.0 if 10 <= t < 30 else -1.0  # noqa: E731
    trace = quantized_failure(tmp_path, lambda t: BREAK if t >= 43 else STALL, grip)
    assert (phase_at(trace, 8), phase_at(trace, 16), phase_at(trace, 40)) == ("approach", "holding", "released")
    ref = np.zeros((8, 7), np.float32)
    ref[:, 6] = 1.0  # reference would close; the quantized chunk at 40 keeps it open
    d = diagnose(trace, 40, ref, 8)
    assert d["gripper_flip"] and d["action_vs_reference"]["gripper_agreement"] == 0.0


def test_branch_trace_replays_exactly_on_its_own(tmp_path):
    trace = quantized_failure(tmp_path, lambda t: BREAK if t >= 43 else STALL)
    env = TaskEnv()
    rec = EpisodeRecorder(tmp_path, "all", video=False)
    stem = tmp_path.joinpath("x").relative_to(tmp_path)
    tk = takeover(env, Scripted(lambda t: 0.0), trace, 40, max_steps=80, replan=8, task_id=0,
                  episode_idx=0, task_description="t", seed=1, reseed_rngs=False, recorder=rec,
                  recorder_kwargs=dict(suite="libero_spatial", task_id=0, episode_idx=0, stem=stem,
                                       initial_state=trace["initial_state"],
                                       settle_steps=int(trace["settle_steps"]),
                                       dummy_action=trace["settle_action"], seed=int(trace["seed"]),
                                       prefix_actions=trace_actions(trace)[:40],
                                       meta={"branch_step": 40}))
    assert tk.success and tk.recording["branch_step"] == 40
    z = np.load(tmp_path / tk.recording["trace"])
    branch = {k: z[k] for k in z.files}
    actions = trace_actions(branch)
    assert len(actions) == tk.env_steps and np.all(actions[40:, 0] == 0)
    states = []
    restore(TaskEnv(), branch, 0)  # sanity: restorable from its own start
    env2 = TaskEnv()
    restore(env2, branch, len(actions), on_step=lambda t, o: states.append(env2.get_sim_state()))
    assert np.array_equal(np.stack(states[40:]), branch["sim_states"])


def test_summary_counts():
    row = lambda c, ts, ph, flip: {"suite": "s", "category": c, "t_star": ts, "episode_steps": 400,  # noqa: E731
                                   "tried": [1, 2], "diagnosis": {"phase": ph, "gripper_flip": flip,
                                                                  "action_vs_reference": {"mean_abs_err": .1}}
                                   if c == "critical_point" else {}}
    s = summarize([row("critical_point", 100, "holding", True), row("critical_point", 300, "approach", False),
                   row("recoverable_to_end", None, None, None)])["by_suite"]["s"]
    assert s["categories"] == {"not_quantization_induced": 0, "recoverable_to_end": 1, "critical_point": 2}
    assert s["t_star_fraction_median"] == pytest.approx(.5) and s["gripper_flip_rate"] == .5
    assert s["phases"] == {"approach": 1, "holding": 1, "released": 0}


def test_resume_skips_episodes_already_analysed_from_the_current_trace(tmp_path):
    import json
    from embodiq.entry.rescue import already_done
    row = (None, {'task_id': 3}, {'episode_idx': 7}, {'trace_sha256': 'abc'})
    out = tmp_path / 'rescue/libero_goal/task3_ep7.json'
    assert not already_done(tmp_path, 'libero_goal', row, True)
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({'source': {'trace_sha256': 'abc'}, 't_star': 40}))
    assert already_done(tmp_path, 'libero_goal', row, False)
    assert not already_done(tmp_path, 'libero_goal', row, True)  # recordings wanted but missing
    out.write_text(json.dumps({'source': {'trace_sha256': 'abc'}, 't_star': 40, 'branch': {}, 'reference': {}}))
    assert already_done(tmp_path, 'libero_goal', row, True)
    out.write_text(json.dumps({'source': {'trace_sha256': 'old'}, 't_star': 40, 'branch': {}, 'reference': {}}))
    assert not already_done(tmp_path, 'libero_goal', row, True)  # made from another trace
