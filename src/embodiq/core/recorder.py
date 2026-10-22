"""Opt-in per-episode recording for failure review and replay.

Recording is a diagnostic mode, not a measurement mode: encoding frames inside
the step loop costs real time, so a recorded run's closed-loop latencies are not
headline numbers (the fixed-input resource bench, which never records, is).

What one recorded episode leaves on disk, next to the task's result JSON:

* ``ep{E}.mp4`` -- agentview | wrist, side by side, rotated upright for viewing
  (robosuite renders upside down; the policies apply their own rotation, which
  is why the raw observation is never touched).
* ``ep{E}.npz`` -- the executed actions, every query's full chunk, its latency
  and executed prefix, proprio, the flattened MuJoCo state at every step, and
  the episode's start: the LIBERO initial state, settle steps, settle action
  and env seed.

The start, not the per-step state, is what makes a failure replayable exactly.
Restoring a mid-episode MuJoCo state does not restore the OSC controller's
internal goal, so relative actions drift from there (measured on a real
400-step LIBERO episode: max state deviation 5.2). Re-running the settle phase
and the recorded actions from the initial state reproduced it bit-exactly
(deviation 0.0), and is how ``tools/replay_episode.py`` reaches step t. The
per-step states are the reference that replay is checked against. Re-running
the *model* is not a replay: bf16 and packed int4 kernels are not bitwise
deterministic and 400 closed-loop steps amplify the difference.

Imports nothing beyond numpy at module level, like the rest of ``core``; the
video writer is resolved lazily so a no-recording run never needs imageio.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from embodiq.core.types import EpisodeRecord, EpisodeStatus

RECORD_MODES = ("off", "failures", "all")
# /2 adds the episode start (initial_state, settle_steps, settle_action, seed).
TRACE_SCHEMA = "embodiq/episode_trace/2"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def view_frame(raw: dict) -> np.ndarray:
    """Upright agentview, with the wrist camera beside it when present.

    Raw robosuite keys, as in ``core.rollout.build_observation``.
    """
    views = [raw[k][::-1, ::-1] for k in ("agentview_image", "robot0_eye_in_hand_image") if k in raw]
    if len(views) == 2 and views[0].shape[0] != views[1].shape[0]:
        views = views[:1]
    return np.ascontiguousarray(np.concatenate(views, axis=1))


def _video_writer(path: Path, fps: int):
    import imageio

    # faststart puts the index first so the browser can start playing (and
    # seek with Range requests) before the whole file has arrived.
    return imageio.get_writer(str(path), format="FFMPEG", mode="I", fps=fps, codec="libx264",
                              pixelformat="yuv420p", macro_block_size=16,
                              ffmpeg_params=["-movflags", "+faststart"], ffmpeg_log_level="error")


class EpisodeRecorder:
    """Collects one episode at a time; ``finish`` decides whether it is kept.

    ``root`` is the run's output directory; paths written into the episode's
    ``aux.recording`` are relative to it so a moved result tree stays valid.
    """

    def __init__(self, root: Path, mode: str, *, fps: int = 20, video: bool = True,
                 sim_state: bool = True, writer_factory=None) -> None:
        if mode not in RECORD_MODES:
            raise ValueError(f"record mode must be one of {RECORD_MODES}, got {mode!r}")
        self.root = Path(root)
        self.mode = mode
        self.fps = fps
        self.video = video
        self.sim_state = sim_state
        self._writer_factory = writer_factory or _video_writer
        self._writer = None
        self._env: Any = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def _stem(self, suite: str, task_id: int, episode_idx: int) -> Path:
        return Path("episodes") / suite / f"task{task_id}" / f"ep{episode_idx:03d}"

    # -- per-episode hooks (called by core.rollout.run_episode) -------------
    def begin(self, env: Any, *, suite: str, task_id: int, episode_idx: int,
              initial_state: Any = None, settle_steps: int = 0, dummy_action: Any = None,
              seed: Optional[int] = None, prefix_actions: Any = None,
              stem: Optional[Path] = None, meta: Optional[dict] = None) -> None:
        """``prefix_actions``: for a branch that starts mid-episode (core.rescue),
        the parent's executed actions before the branch point, so the trace
        alone replays exactly. ``stem``/``meta`` place and label such a branch."""
        self._env = env
        self.start = {} if initial_state is None else {
            "initial_state": np.asarray(initial_state, dtype=np.float64),
            "settle_steps": np.int32(settle_steps),
            "settle_action": np.asarray(dummy_action if dummy_action is not None else [], dtype=np.float64),
            # -1: the env was not reseeded per episode, so replay keeps its construction seed
            "seed": np.int64(-1 if seed is None else seed),
        }
        if prefix_actions is not None:
            self.start["prefix_actions"] = np.asarray(prefix_actions, dtype=np.float32).reshape(-1, 7)
        self.meta = meta or {}
        self.suite, self.task_id, self.episode_idx = suite, task_id, episode_idx
        self.stem = stem or self._stem(suite, task_id, episode_idx)
        (self.root / self.stem).parent.mkdir(parents=True, exist_ok=True)
        self._tmp_video = self.root / self.stem.parent / f".{self.stem.name}.{os.getpid()}.mp4"
        self._writer = None
        self.actions: list[np.ndarray] = []
        self.proprio: list[np.ndarray] = []
        self.sim_states: list[np.ndarray] = []
        self.query_t: list[int] = []
        self.chunks: list[np.ndarray] = []
        self.num_valid: list[int] = []
        self.latency: list[float] = []
        self.n_frames = 0

    def observe(self, raw: dict, proprio: Optional[np.ndarray] = None) -> None:
        """One call per observed state: after settling, then after every step."""
        if proprio is not None:
            self.proprio.append(np.asarray(proprio, dtype=np.float32))
        if self.sim_state and hasattr(self._env, "get_sim_state"):
            self.sim_states.append(np.asarray(self._env.get_sim_state(), dtype=np.float64))
        if self.video:
            frame = view_frame(raw)
            if self._writer is None:
                self._writer = self._writer_factory(self._tmp_video, self.fps)
            self._writer.append_data(frame)
            self.n_frames += 1

    def on_query(self, t: int, chunk: Any, executed: int) -> None:
        self.query_t.append(t)
        self.chunks.append(np.asarray(chunk.actions, dtype=np.float32))
        self.num_valid.append(executed)
        self.latency.append(float(chunk.query_latency_s))

    def on_action(self, action: np.ndarray) -> None:
        self.actions.append(np.asarray(action, dtype=np.float32))

    def finish(self, rec: EpisodeRecord) -> Optional[dict]:
        """Close the episode. Returns the ``aux.recording`` entry, or None if discarded."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        keep = self.mode == "all" or (self.mode == "failures" and rec.status is not EpisodeStatus.SUCCESS)
        if not keep:
            self._tmp_video.unlink(missing_ok=True)
            return None
        out: dict = {"schema": TRACE_SCHEMA, "mode": self.mode, "fps": self.fps}
        if self.n_frames:
            video = self.root / self.stem.with_suffix(".mp4")
            os.replace(self._tmp_video, video)
            out.update(video=str(self.stem.with_suffix(".mp4")), video_sha256=_sha256(video),
                       n_frames=self.n_frames)
        trace = self.root / self.stem.with_suffix(".npz")
        width = max((c.shape[0] for c in self.chunks), default=0)
        chunks = np.zeros((len(self.chunks), width, 7), dtype=np.float32)
        for i, c in enumerate(self.chunks):
            chunks[i, :c.shape[0]] = c
        arrays = {
            "actions": np.asarray(self.actions, dtype=np.float32).reshape(-1, 7),
            "query_t": np.asarray(self.query_t, dtype=np.int32),
            "chunks": chunks,
            "chunk_len": np.asarray([c.shape[0] for c in self.chunks], dtype=np.int32),
            "num_valid": np.asarray(self.num_valid, dtype=np.int32),
            "query_latency_s": np.asarray(self.latency, dtype=np.float64),
            "proprio": np.asarray(self.proprio, dtype=np.float32).reshape(len(self.proprio), -1),
        }
        if self.sim_states:
            arrays["sim_states"] = np.stack(self.sim_states)
        arrays.update(self.start)
        tmp = trace.parent / f".{trace.name}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, trace)
        out.update(trace=str(self.stem.with_suffix(".npz")), trace_sha256=_sha256(trace),
                   status=rec.status.value, env_steps=rec.env_steps, **self.meta)
        return out

    def abort(self) -> None:
        """Drop a half-written episode (the rollout raised past us)."""
        if self._writer is not None:
            try:
                self._writer.close()
            finally:
                self._writer = None
        tmp = getattr(self, "_tmp_video", None)
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def trace_actions(trace: dict) -> np.ndarray:
    """Every executed action from the episode start: a branch's prefix, then its own."""
    own = np.asarray(trace["actions"], dtype=np.float32).reshape(-1, 7)
    prefix = trace.get("prefix_actions")
    return own if prefix is None else np.concatenate([np.asarray(prefix).reshape(-1, 7), own])


def trace_t0(trace: dict) -> int:
    """Absolute step at which a trace's own actions (and sim_states) begin."""
    prefix = trace.get("prefix_actions")
    return 0 if prefix is None else int(np.asarray(prefix).reshape(-1, 7).shape[0])


def restore(env: Any, trace: dict, step: int = 0, *, seed: int = 0, on_step=None):
    """Bring ``env`` to the state after ``step`` executed actions; returns (obs, exact).

    Exact when the trace carries its start (embodiq/episode_trace/2): the settle
    phase and the recorded actions are re-executed, which reproduces a LIBERO
    episode bit-exactly. Older traces only allow restoring the recorded MuJoCo
    state, which omits the OSC controller goal and drifts from there.
    ``on_step(t, obs)`` runs after settling (t=0) and after each re-executed action.
    """
    exact = "initial_state" in trace
    recorded_seed = int(trace["seed"]) if exact else -1
    env.seed(recorded_seed if recorded_seed >= 0 else seed)
    env.reset()
    if not exact:
        return env.set_init_state(trace["sim_states"][step]), False
    obs = env.set_init_state(trace["initial_state"])
    for _ in range(int(trace["settle_steps"])):
        obs, _r, _d, _i = env.step(np.asarray(trace["settle_action"]).tolist())
    if on_step is not None:
        on_step(0, obs)
    actions = trace_actions(trace)
    if step > len(actions):
        raise ValueError(f"step {step} beyond the {len(actions)} recorded actions")
    for t in range(step):
        obs, _r, _d, _i = env.step(actions[t].tolist())
        if on_step is not None:
            on_step(t + 1, obs)
    return obs, True
