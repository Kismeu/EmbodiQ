"""Differential rescue: where did a quantized policy lose a task FP16 would have kept?

For an episode the quantized policy failed, restore the exact state at step t
(core.recorder.restore re-executes the recorded start and actions, bit-exact on
LIBERO) and hand control to the reference policy for the remaining budget. If
it still succeeds, the quantized policy had not yet lost the task at t.

Searching t over the quantized run's query boundaries gives

* ``not_quantization_induced`` -- the reference fails even from t = 0;
* ``recoverable_to_end``      -- it succeeds even from the last query: the
  quantized policy never made an unrecoverable error, it ran out of time
  (dithering, re-grasping);
* ``critical_point``          -- the point of no return: the latest rescuable
  boundary t* and the next one t*', from which no later takeover succeeds.
  Quantization committed the decisive error within [t*, t*').

Rescuability is NOT monotone in t. On a real LIBERO episode (VLA-Adapter RTN,
libero_goal task 0) takeovers succeeded at 0-32, failed at 40-56, succeeded
again at 64-88 and failed from 96 on: some intermediate states are hard for
the reference itself without the task being lost. Bisection, which assumes
monotonicity, returned 32/40 there. So the search runs backward from the end
for the latest rescuable boundary, and earlier failing takeovers are reported
separately as ``transient`` windows -- diagnostic, not the verdict.

``mode="backward"`` samples every ``stride``-th boundary from the end, refines
below the first failing sample above the latest rescuable one, and also tests
the coarse samples below t* so transient windows show up at that resolution. A
rescuable window narrower than the stride above t* can be missed.
``mode="scan"`` tests every ``stride``-th boundary (stride 1: all) and is
exhaustive at stride 1.

Takeover happens only at query boundaries, where the quantized policy also
re-planned, so the reference never inherits half of someone else's chunk.

numpy-only, like the rest of core: env, policies and torch are passed in.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from embodiq.core.fidelity import compare_actions
from embodiq.core.recorder import restore, trace_actions, trace_t0
from embodiq.core.rollout import continue_episode, reseed
from embodiq.core.types import EpisodeRecord, EpisodeStatus

RESCUE_SCHEMA = "embodiq/rescue/1"
CATEGORIES = ("not_quantization_induced", "recoverable_to_end", "critical_point")


@dataclass
class Takeover:
    t: int
    success: bool
    status: str
    env_steps: int  # absolute step the takeover episode ended at
    first_chunk: Optional[np.ndarray] = field(default=None, repr=False)
    first_executed: int = 0
    recording: Optional[dict] = None


def query_boundaries(trace: dict) -> list[int]:
    """Absolute steps at which the recorded policy queried (and so re-planned)."""
    t0 = trace_t0(trace)
    return sorted({t0 + int(t) for t in np.asarray(trace["query_t"]).ravel()})


def _windows(tried: dict[int, bool], below: int) -> list[list[int]]:
    """Maximal runs of consecutive tested failures before ``below``, as [first, last] steps."""
    out: list[list[int]] = []
    for t in sorted(t for t in tried if t < below):
        if not tried[t]:
            if out and out[-1][2]:
                out[-1][1] = t
            else:
                out.append([t, t, True])
        elif out:
            out[-1][2] = False
    return [[a, b] for a, b, _ in out]


def search(run: Callable[[int], bool], boundaries: list[int], *, mode: str = "backward",
           stride: Optional[int] = None) -> dict:
    """Locate the point of no return given ``run(t) -> rescued?``. Pure; ``run`` is memoized.

    ``stride`` defaults to 4 for backward and 1 (exhaustive) for scan.
    """
    if mode not in ("backward", "scan"):
        raise ValueError("mode must be backward or scan")
    stride = max(1, stride if stride is not None else (4 if mode == "backward" else 1))
    if not boundaries:
        raise ValueError("no query boundaries")
    tried: dict[int, bool] = {}

    def ok(t: int) -> bool:
        if t not in tried:
            tried[t] = bool(run(t))
        return tried[t]

    out: dict[str, Any] = {"mode": mode, "n_boundaries": len(boundaries), "t_star": None, "t_lost": None}
    if not ok(boundaries[0]):
        out["category"] = "not_quantization_induced"
    elif ok(boundaries[-1]):
        out["category"] = "recoverable_to_end"
    else:
        out["category"] = "critical_point"
        last = len(boundaries) - 1
        if mode == "backward":
            # coarse, from the end: first sample (going back) that is rescuable
            samples = list(range(last, -1, -stride))
            if samples[-1] != 0:
                samples.append(0)
            hi = last
            for i in samples:
                if ok(boundaries[i]):
                    lo = i
                    break
                hi = i
            # refine: latest rescuable strictly below the failing sample hi
            for i in range(hi - 1, lo, -1):
                if ok(boundaries[i]):
                    lo = i
                    break
            # the coarse samples below t* too: a few takeovers that expose transient
            # windows (at coarse resolution) and make monotonic_on_tested meaningful
            for i in samples:
                if i < lo:
                    ok(boundaries[i])
            hi = lo + 1  # tested and failing: either refined above, or the coarse sample
        else:
            for i in sorted(set(range(0, last + 1, stride)) | {last}):
                ok(boundaries[i])
            lo = max(i for i, t in enumerate(boundaries) if tried.get(t))
            hi = min(i for i, t in enumerate(boundaries) if i > lo and t in tried)
        out["t_star"], out["t_lost"] = boundaries[lo], boundaries[hi]
        out["transient"] = _windows(tried, boundaries[lo])
        out["first_loss"] = out["transient"][0][0] if out["transient"] else out["t_lost"]
        out["monotonic_on_tested"] = not out["transient"]
    out["tried"] = [{"t": t, "rescued": r} for t, r in sorted(tried.items())]
    return out


def phase_at(trace: dict, t: int) -> str:
    """approach (gripper never closed yet), holding (closed), released (reopened)."""
    grip = np.sign(trace_actions(trace)[:t, 6]) if t else np.zeros(0)
    if not len(grip) or not (grip > 0).any():
        return "approach"
    return "holding" if grip[-1] > 0 else "released"


def recorded_chunk(trace: dict, t: int) -> Optional[np.ndarray]:
    """The quantized policy's executed prefix of the chunk it produced at step t."""
    t0 = trace_t0(trace)
    q = np.asarray(trace["query_t"]).ravel()
    hits = np.nonzero(q == t - t0)[0]
    if not len(hits):
        return None
    i = int(hits[0])
    return np.asarray(trace["chunks"][i][: int(trace["num_valid"][i])], dtype=np.float32)


class _FirstChunk:
    """Recorder-shaped tap: keeps the takeover's first chunk, forwards to a real recorder."""

    enabled = True

    def __init__(self, inner=None):
        self.inner = inner
        self.chunk: Optional[np.ndarray] = None
        self.executed = 0

    def observe(self, raw, proprio=None):
        if self.inner is not None:
            self.inner.observe(raw, proprio)

    def on_query(self, t, chunk, executed):
        if self.chunk is None:
            self.chunk, self.executed = np.asarray(chunk.actions, dtype=np.float32), executed
        if self.inner is not None:
            self.inner.on_query(t, chunk, executed)

    def on_action(self, action):
        if self.inner is not None:
            self.inner.on_action(action)


def takeover(env: Any, policy: Any, trace: dict, t: int, *, max_steps: int, replan: int,
             task_id: int, episode_idx: int, task_description: str, seed: int,
             reseed_rngs: bool, recorder: Any = None, recorder_kwargs: Optional[dict] = None) -> Takeover:
    """Restore step ``t`` exactly, then let ``policy`` run the rest of the budget."""
    if reseed_rngs:
        reseed(seed)
    obs, exact = restore(env, trace, t)
    if not exact:
        raise ValueError("trace has no recorded start (embodiq/episode_trace/2 needed for takeover)")
    policy.reset(task_id=task_id, episode_idx=episode_idx, task_description=task_description, seed=seed)
    if recorder is not None:
        recorder.begin(env, **(recorder_kwargs or {}))
    tap = _FirstChunk(recorder)
    rec = EpisodeRecord(episode_idx=episode_idx, status=EpisodeStatus.TIMEOUT, env_steps=t,
                        n_queries=0, seed=seed)
    try:
        rec = continue_episode(env, policy, obs, rec, t0=t, max_steps=max_steps, replan=replan,
                               task_description=task_description, recorder=tap)
    except BaseException:
        if recorder is not None:
            recorder.abort()
        raise
    recording = recorder.finish(rec) if recorder is not None else None
    return Takeover(t=t, success=rec.status is EpisodeStatus.SUCCESS, status=rec.status.value,
                    env_steps=rec.env_steps, first_chunk=tap.chunk, first_executed=tap.executed,
                    recording=recording)


def diagnose(trace: dict, t_star: int, reference_chunk: Optional[np.ndarray], executed: int) -> dict:
    """What the two policies did at the critical point, and in which phase of the task."""
    out: dict[str, Any] = {"phase": phase_at(trace, t_star)}
    quant = recorded_chunk(trace, t_star)
    if quant is None or reference_chunk is None:
        return out
    n = min(len(quant), executed or len(quant), len(reference_chunk))
    ref = np.asarray(reference_chunk[:n], dtype=np.float32)
    summary = compare_actions({"t": ref}, {"t": quant[:n]})
    out["action_vs_reference"] = {k: summary[k] for k in ("mean_abs_err", "max_abs_err", "mean_cos",
                                                          "gripper_agreement")}
    out["gripper_flip"] = bool(np.any(np.sign(ref[:, 6]) != np.sign(quant[:n, 6])))
    out["reference_chunk"] = ref.round(5).tolist()
    out["quantized_chunk"] = quant[:n].round(5).tolist()
    return out


def summarize(rows: list[dict]) -> dict:
    """Per-suite counts, critical-point positions and phases."""
    out: dict[str, Any] = {"schema": RESCUE_SCHEMA + "/summary", "n_episodes": len(rows), "by_suite": {}}
    for suite in sorted({r["suite"] for r in rows}):
        sel = [r for r in rows if r["suite"] == suite]
        crit = [r for r in sel if r["category"] == "critical_point"]
        frac = [r["t_star"] / r["episode_steps"] for r in crit if r["episode_steps"]]
        flips = [r["diagnosis"].get("gripper_flip") for r in crit if "gripper_flip" in r["diagnosis"]]
        errs = [r["diagnosis"]["action_vs_reference"]["mean_abs_err"] for r in crit
                if "action_vs_reference" in r["diagnosis"]]
        out["by_suite"][suite] = {
            "n": len(sel),
            "categories": {c: sum(r["category"] == c for r in sel) for c in CATEGORIES},
            "t_star_fraction_median": float(np.median(frac)) if frac else None,
            "t_star_fraction_quartiles": [float(np.percentile(frac, 25)), float(np.percentile(frac, 75))]
            if frac else None,
            "phases": {p: sum(r["diagnosis"]["phase"] == p for r in crit)
                       for p in ("approach", "holding", "released")},
            "gripper_flip_rate": (sum(flips) / len(flips)) if flips else None,
            "action_mean_abs_err_median": float(np.median(errs)) if errs else None,
            "takeovers_per_episode": float(np.mean([len(r["tried"]) for r in sel])) if sel else None,
            # episodes whose reference also failed from some state before t*
            "with_transient_window": sum(bool(r.get("transient")) for r in crit),
        }
    return out


def takeover_dict(tk: Takeover) -> dict:
    d = asdict(tk)
    d.pop("first_chunk")
    return d
