"""The single episode loop, shared by all three backends.

It touches only ``env.reset()``, ``env.set_init_state()``, ``env.step()`` and
``env.close()`` -- a robosuite 1.4.1 surface that is identical under mujoco
3.3.0 and 3.3.2 -- so one implementation is vendored into all three prefixes.
Everything version-sensitive lives behind ``Policy`` and ``EnvFactory``.

Three things this loop does that none of the three repo loops do:

1. **Four-state termination.** Both Prismatic loops
   (``openvla/.../run_libero_eval.py:235-238``, ``VLA-Adapter/...:365``) wrap the
   step body in a bare ``except Exception`` and let the episode fall through as
   ``success=False``. An OOM, a shape bug, or a broken quantized kernel then
   looks exactly like a policy failure, and "RTN loses 4 points" might be four
   OOMs. Model errors are typed and count as failures; environment errors are
   invalid trials, and OOM/interrupts propagate to stop the worker.
2. **Executed prefix != chunk length.** FastWAM predicts 32 actions and executes
   10. A loop that assumes they are equal works on two of three models.
3. **Video is opt-in and frames are not even accumulated when off.** Both repos
   append unconditionally and write an MP4 per episode; at 1-3 s per episode
   that is 10-30% of a VLA-Adapter episode and it would land in the throughput
   numbers. Recording (``core.recorder``) is a separate diagnostic mode for the
   same reason.
"""

from __future__ import annotations

import dataclasses
import math
import time
import traceback
from typing import Any, Callable, Optional, Protocol

import numpy as np

from embodiq.core.protocol import RolloutProtocol
from embodiq.core.timing import LatencyAccumulator
from embodiq.core.types import (
    CAM_AGENTVIEW,
    CAM_WRIST,
    EpisodeRecord,
    EpisodeStatus,
    Observation,
    Policy,
)


class EnvFactory(Protocol):
    def make(self, suite: str, task_id: int, *, resolution: int, seed: int) -> tuple[Any, str]: ...
    def dummy_action(self) -> list[float]: ...
    def initial_states(self, suite: str, task_id: int, n: int) -> np.ndarray: ...


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Identical to the copy in all three repos (they each vendor it)."""
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * np.arccos(q[3])) / den


def proprio_of(raw: dict) -> np.ndarray:
    return np.concatenate(
        (raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"]), raw["robot0_gripper_qpos"])
    ).astype(np.float32)


def build_observation(raw: dict, t: int, task_description: str) -> Observation:
    """Raw robosuite obs -> Observation. No rotation, no resize, no normalization."""
    images = {CAM_AGENTVIEW: raw["agentview_image"]}
    if "robot0_eye_in_hand_image" in raw:
        images[CAM_WRIST] = raw["robot0_eye_in_hand_image"]
    return Observation(images=images, proprio=proprio_of(raw), raw=raw, t=t,
                       task_description=task_description)


def run_episode(
    env: Any,
    policy: Policy,
    protocol: RolloutProtocol,
    *,
    suite: str,
    task_id: int,
    episode_idx: int,
    initial_state: np.ndarray,
    task_description: str,
    dummy_action: list[float],
    accumulator: Optional[LatencyAccumulator] = None,
    obs_sink: Optional[Callable[[Observation], None]] = None,
    frame_sink: Optional[Callable[[np.ndarray], None]] = None,
    recorder: Any = None,
    delay: Optional[InferenceDelay] = None,
) -> EpisodeRecord:
    """One episode. ``recorder`` (a ``core.recorder.EpisodeRecorder``) is opt-in
    and sees every exit path: kept or discarded on return, aborted on a fatal
    error that propagates."""
    if recorder is None or not recorder.enabled:
        return _run_episode(env, policy, protocol, suite=suite, task_id=task_id,
                            episode_idx=episode_idx, initial_state=initial_state,
                            task_description=task_description, dummy_action=dummy_action,
                            accumulator=accumulator, obs_sink=obs_sink, frame_sink=frame_sink, delay=delay)
    recorder.begin(env, suite=suite, task_id=task_id, episode_idx=episode_idx,
                   initial_state=initial_state, settle_steps=protocol.num_steps_wait,
                   dummy_action=dummy_action,
                   seed=protocol.episode_seed(task_id, episode_idx) if protocol.reseed_each_episode else None)
    try:
        rec = _run_episode(env, policy, protocol, suite=suite, task_id=task_id,
                           episode_idx=episode_idx, initial_state=initial_state,
                           task_description=task_description, dummy_action=dummy_action,
                           accumulator=accumulator, obs_sink=obs_sink, frame_sink=frame_sink,
                           recorder=recorder, delay=delay)
    except BaseException:
        recorder.abort()
        raise
    recording = recorder.finish(rec)
    if recording is not None:
        rec.aux["recording"] = recording
    return rec


def _run_episode(
    env: Any,
    policy: Policy,
    protocol: RolloutProtocol,
    *,
    suite: str,
    task_id: int,
    episode_idx: int,
    initial_state: np.ndarray,
    task_description: str,
    dummy_action: list[float],
    accumulator: Optional[LatencyAccumulator] = None,
    obs_sink: Optional[Callable[[Observation], None]] = None,
    frame_sink: Optional[Callable[[np.ndarray], None]] = None,
    recorder: Any = None,
    delay: Optional[InferenceDelay] = None,
) -> EpisodeRecord:
    seed = protocol.episode_seed(task_id, episode_idx)
    replan = protocol.replan_steps or policy.spec.default_replan_steps
    max_steps = protocol.steps_for(suite)

    rec = EpisodeRecord(
        episode_idx=episode_idx, status=EpisodeStatus.TIMEOUT, env_steps=0, n_queries=0, seed=seed
    )

    def fail(status: EpisodeStatus, exc: BaseException) -> EpisodeRecord:
        return _fail(rec, status, exc)

    try:
        if protocol.reseed_each_episode:
            reseed(seed)
            env.seed(seed)
        env.reset()
        obs = env.set_init_state(initial_state)
    except BaseException as exc:
        _reraise_fatal(exc)
        return fail(EpisodeStatus.ENV_ERROR, exc)
    try:
        policy.reset(
            task_id=task_id, episode_idx=episode_idx,
            task_description=task_description, seed=seed,
        )
    except BaseException as exc:  # noqa: BLE001
        _reraise_fatal(exc)
        return fail(EpisodeStatus.POLICY_ERROR, exc)

    # Settle period. Excluded from step counts, from latency denominators and
    # from video -- otherwise the wait steps inflate n_env_steps and deflate
    # per_env_step_s by ~5%.
    try:
        for _ in range(protocol.num_steps_wait):
            obs, _, _, _ = env.step(dummy_action)
    except BaseException as exc:  # noqa: BLE001
        _reraise_fatal(exc)
        return fail(EpisodeStatus.ENV_ERROR, exc)

    return continue_episode(env, policy, obs, rec, t0=0, max_steps=max_steps, replan=replan,
                            task_description=task_description, accumulator=accumulator,
                            obs_sink=obs_sink, frame_sink=frame_sink, recorder=recorder, delay=delay)


@dataclasses.dataclass(frozen=True)
class InferenceDelay:
    """Inference time in the loop: the robot does not stop while the model computes.

    A query issued at control step ``t`` answers at ``t + steps``. Meanwhile:

    - ``blocking``: the robot holds still (zero motion, last gripper command);
    - ``async``: it keeps executing the rest of the previous chunk, holding only once that
      runs out, and the first ``steps`` actions of the new chunk -- planned for times that
      have passed -- are skipped. A chunk with nothing left after the skip executes its
      last action once (one-action policies thus act on an observation ``steps`` old).

    ``steps = 0`` (or mode ``none``) is the usual evaluation, where the simulator waits.
    The delay is fixed per run, not measured live, so results stay reproducible; the
    milliseconds it stands for and the control rate are recorded with it.
    """

    mode: str = "none"
    steps: int = 0
    ms: float = 0.0
    control_hz: float = 20.0   # LIBERO's control frequency

    MODES = ("none", "blocking", "async")

    def __post_init__(self) -> None:
        if self.mode not in self.MODES:
            raise ValueError(f"inference delay mode must be one of {self.MODES}")
        if self.steps < 0 or (self.mode == "none" and self.steps):
            raise ValueError("invalid inference delay")

    @classmethod
    def from_ms(cls, mode: str, ms: float, control_hz: float = 20.0) -> "InferenceDelay":
        if mode == "none":
            return cls()
        if ms < 0:
            raise ValueError("latency must be non-negative")
        return cls(mode=mode, steps=int(math.ceil(ms * control_hz / 1000 - 1e-9)), ms=float(ms),
                   control_hz=float(control_hz))

    @property
    def active(self) -> bool:
        return self.mode != "none" and self.steps > 0


def continue_episode(
    env: Any,
    policy: Policy,
    obs: dict,
    rec: EpisodeRecord,
    *,
    t0: int,
    max_steps: int,
    replan: int,
    task_description: str,
    accumulator: Optional[LatencyAccumulator] = None,
    obs_sink: Optional[Callable[[Observation], None]] = None,
    frame_sink: Optional[Callable[[np.ndarray], None]] = None,
    recorder: Any = None,
    delay: Optional[InferenceDelay] = None,
) -> EpisodeRecord:
    """The closed loop from an already-settled state at step ``t0``.

    ``max_steps`` is the episode's total budget, so a policy taking over at
    ``t0`` (core.rescue) gets exactly the steps the original episode had left.
    ``rec.env_steps`` is the absolute step at which the episode ended.
    ``delay`` puts inference time into the loop (``InferenceDelay``).
    """
    pending: list[np.ndarray] = []
    tail: list[np.ndarray] = []          # async: the previous chunk beyond what was planned
    gripper = -1.0                       # the hold action keeps the last gripper command
    held = skipped = 0
    env_time = 0.0
    t = t0
    lag = delay.steps if delay is not None and delay.active else 0
    if recorder is not None:
        recorder.observe(obs, proprio_of(obs))

    def step(action: np.ndarray):
        """One control step; returns (done, failed record or None)."""
        nonlocal obs, env_time, t, gripper
        if recorder is not None:
            recorder.on_action(action)
        try:
            start = time.perf_counter()
            obs, _reward, done, _info = env.step(action.tolist())
            env_time += time.perf_counter() - start
        except BaseException as exc:  # noqa: BLE001
            _reraise_fatal(exc)
            rec.env_steps, rec.env_step_s_total = t, env_time
            return False, _fail(rec, EpisodeStatus.ENV_ERROR, exc)
        gripper = float(action[-1])
        t += 1
        # Recording sits inside the step loop but outside env_time: it is
        # excluded from per-env-step latency, though not from wall time.
        if recorder is not None:
            recorder.observe(obs, proprio_of(obs))
        if frame_sink is not None:
            frame_sink(obs["agentview_image"])
        return bool(done), None

    done = False
    while t < max_steps and not done:
        if not pending:
            t_query = t
            try:
                observation = build_observation(obs, t, task_description)
                if obs_sink is not None:
                    obs_sink(observation)
                chunk = policy(observation)
            except BaseException as exc:  # noqa: BLE001
                _reraise_fatal(exc)
                rec.env_steps, rec.env_step_s_total = t, env_time
                return _fail(rec, EpisodeStatus.POLICY_ERROR, exc)

            n = min(chunk.num_valid, replan, chunk.actions.shape[0])
            if lag:
                # the robot moves on while the model computes
                for _ in range(lag):
                    if t >= max_steps or done:
                        break
                    if delay.mode == "async" and tail:
                        action = tail.pop(0)
                    else:
                        action = np.array([0.0] * 6 + [gripper], dtype=np.float32)
                        held += 1
                    done, failed = step(action)
                    if failed is not None:
                        return failed
                skip = lag if delay.mode == "async" else 0
                valid = min(chunk.num_valid, chunk.actions.shape[0])
                if skip < valid:
                    plan = [chunk.actions[i] for i in range(skip, min(skip + n, valid))]
                else:
                    plan = [chunk.actions[valid - 1]]
                skipped += min(skip, valid - 1)
                tail = ([chunk.actions[i] for i in range(skip + len(plan), valid)]
                        if delay.mode == "async" else [])
            else:
                plan = [chunk.actions[i] for i in range(n)]
            pending = plan
            if recorder is not None:
                recorder.on_query(t_query, chunk, len(plan))
            rec.n_queries += 1
            rec.query_latency_s.append(chunk.query_latency_s)
            if accumulator is not None:
                accumulator.add_query(chunk.query_latency_s)
            if done or t >= max_steps:
                break

        done, failed = step(pending.pop(0))
        if failed is not None:
            return failed

    if done:
        rec.status = EpisodeStatus.SUCCESS
    if lag:
        rec.aux["inference_delay"] = {"held_steps": held, "skipped_actions": skipped}
    rec.env_steps = t
    rec.env_step_s_total = env_time
    if accumulator is not None:
        accumulator.add_env_steps(t - t0, env_time)
    return rec


def reseed(seed: int) -> None:
    """Python, NumPy, torch and CUDA RNGs, as unified.v2+ do before every episode."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fail(rec: EpisodeRecord, status: EpisodeStatus, exc: BaseException) -> EpisodeRecord:
    rec.status = status
    rec.error = {
        "type": type(exc).__name__,
        "msg": str(exc)[:512],
        "traceback": "".join(traceback.format_exception(exc))[-4096:],
    }
    return rec


def _reraise_fatal(exc: BaseException) -> None:
    """Never swallow these. An OOM recorded as a failed episode is the exact bug
    this module exists to prevent, and a KeyboardInterrupt must reach the user."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        raise exc
    if type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
        raise exc
