"""The evaluator side of a remote policy: ``RemotePolicy`` behaves like any local backend.

Observation formats (``--remote-format``):

- ``openpi_libero``: what openpi's LIBERO example sends, so an openpi server for LIBERO
  works as is. Both cameras rotated 180 degrees and resized with padding to 224 (PIL
  bilinear), ``observation/state`` = eef position | axis-angle | gripper qpos (float64),
  and ``prompt``.
- ``embodiq``: the raw simulator view, for servers that do their own preprocessing:
  ``images`` (camera name -> uint8 HWC at the env resolution, unrotated), ``state``
  (float32, same layout), ``prompt``, ``t`` and ``episode`` (task id, episode index,
  seed), so a stateful server can tell when a new episode starts.

The reply is a dict with ``actions``: a (K, 7) chunk (or one (7,) action), gripper in
the environment's convention (-1 open, +1 close). Optional ``num_valid`` limits how many
of the K actions may be executed; ``server_timing.infer_ms`` (openpi's field) lets the
report separate model time from network time.
"""
from __future__ import annotations

import inspect
import json
import time
from typing import Any, Callable

import numpy as np

from embodiq.core.types import (CAM_AGENTVIEW, CAM_WRIST, ActionChunk, GripperConvention, MemoryReport,
                                Observation, Policy, PolicySpec)
from embodiq.remote import codec

FORMATS = ("openpi_libero", "embodiq")
ENV_RESOLUTION = 256


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Aspect-preserving bilinear resize into a zero canvas (openpi's resize_with_pad)."""
    from PIL import Image
    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    ratio = max(w / width, h / height)
    rw, rh = int(w / ratio), int(h / ratio)
    resized = Image.fromarray(image).resize((rw, rh), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - rw) / 2)), max(0, int((height - rh) / 2))))
    return np.asarray(canvas)


def _axisangle(quat) -> np.ndarray:
    from embodiq.core.rollout import quat2axisangle
    return quat2axisangle(np.asarray(quat))


def encode(fmt: str, obs: Observation, episode: dict) -> dict:
    if fmt == "openpi_libero":
        raw = obs.raw
        state = np.concatenate((raw["robot0_eef_pos"], _axisangle(raw["robot0_eef_quat"]), raw["robot0_gripper_qpos"]))
        return {"observation/image": resize_with_pad(np.ascontiguousarray(obs.images[CAM_AGENTVIEW][::-1, ::-1]), 224, 224),
                "observation/wrist_image": resize_with_pad(np.ascontiguousarray(obs.images[CAM_WRIST][::-1, ::-1]), 224, 224),
                "observation/state": state, "prompt": str(obs.task_description)}
    if fmt == "embodiq":
        # the rest of the simulator state (FastWAM reads it), without the camera images sent above
        raw = {k: np.asarray(v) for k, v in obs.raw.items()
               if not k.endswith("_image") and isinstance(v, (np.ndarray, np.generic, float, int))}
        return {"images": {k: np.ascontiguousarray(v) for k, v in obs.images.items()},
                "state": obs.proprio.astype(np.float32), "raw": raw, "prompt": str(obs.task_description),
                "t": int(obs.t), "episode": dict(episode)}
    raise ValueError(f"unknown remote observation format {fmt!r}; expected one of {FORMATS}")


def _jsonable(value):
    """Server metadata as it can be stored in a result (bytes keys, numpy values)."""
    if isinstance(value, dict):
        return {(k.decode() if isinstance(k, bytes) else str(k)): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


class WebsocketTransport:
    """One blocking websocket connection; the server's metadata is its first message."""

    def __init__(self, uri: str, *, api_key: str | None = None, connect_timeout: float = 300.0):
        self.uri, self.api_key, self.connect_timeout = uri, api_key, connect_timeout
        self.ws = None

    def connect(self) -> dict:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect
        deadline = time.monotonic() + self.connect_timeout
        headers = {"Authorization": f"Api-Key {self.api_key}"} if self.api_key else None
        while True:
            try:
                # never through an HTTP(S)_PROXY from the environment: the policy server is a direct peer
                # (websockets >= 15 would otherwise tunnel through it and the handshake fails)
                kwargs = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
                self.ws = connect(self.uri, compression=None, max_size=None, additional_headers=headers, **kwargs)
                return codec.unpackb(self.ws.recv())
            except (OSError, WebSocketException):   # not listening yet, or still starting up
                if time.monotonic() > deadline:
                    raise ConnectionError(f"no policy server at {self.uri} after {self.connect_timeout:.0f} s")
                time.sleep(2)

    def request(self, payload: dict) -> dict:
        self.ws.send(codec.packb(payload))
        reply = self.ws.recv()
        if isinstance(reply, str):   # openpi's server sends the traceback as text, then closes
            raise RuntimeError(f"policy server error:\n{reply}")
        return codec.unpackb(reply)

    def close(self) -> None:
        if self.ws is not None:
            self.ws.close()
            self.ws = None


class _NoProbe:
    def reset_peak(self) -> None:
        return None


class RemotePolicy(Policy):
    """A policy served elsewhere. Memory and GPU time are the server's; latency here is the
    round trip as the robot would see it, with the server's own inference time alongside."""

    def __init__(self, uri: str, fmt: str = "openpi_libero", *, replan_steps: int | None = None,
                 model_id: str | None = None, transport: Any = None, api_key: str | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        if fmt not in FORMATS:
            raise ValueError(f"unknown remote observation format {fmt!r}; expected one of {FORMATS}")
        self.uri, self.fmt, self.replan_steps, self.model_id = uri, fmt, replan_steps, model_id
        self.transport = transport or WebsocketTransport(uri, api_key=api_key)
        self.clock = clock
        self._probe = _NoProbe()
        self._episode: dict = {}
        self._server_ms: list = []
        self.metadata: dict = {}

    def _blank(self) -> Observation:
        zeros = np.zeros((ENV_RESOLUTION, ENV_RESOLUTION, 3), np.uint8)
        raw = {"robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
               "robot0_gripper_qpos": np.zeros(2)}
        return Observation(images={CAM_AGENTVIEW: zeros, CAM_WRIST: zeros}, proprio=np.zeros(8, np.float32),
                           raw=raw, t=0, task_description="probe")

    def load(self) -> None:
        self.metadata = _jsonable(self.transport.connect() or {})
        # one query on a blank observation fixes the chunk length the server returns
        k = self._decode(self.transport.request(encode(self.fmt, self._blank(), {"probe": True})))[0].shape[0]
        replan = self.replan_steps or self.metadata.get("replan_steps") or k
        if not 1 <= replan <= k:
            raise ValueError(f"replan_steps={replan} but the server returns chunks of {k}")
        self.spec = PolicySpec(
            model_id=self.model_id or str(self.metadata.get("model_id") or self.metadata.get("name") or "remote"),
            family="remote", checkpoint=self.uri, cameras=(CAM_AGENTVIEW, CAM_WRIST),
            env_resolution=ENV_RESOLUTION, uses_proprio=True, chunk_size=k, default_replan_steps=int(replan),
            gripper=GripperConvention.ENV_NATIVE, torch_dtype=str(self.metadata.get("dtype", "unknown")),
            extra={"remote": True, "uri": self.uri, "format": self.fmt,
                   "server_metadata": json.loads(json.dumps(self.metadata, default=str))})

    def reset(self, *, task_id: int, episode_idx: int, task_description: str, seed: int) -> None:
        self._episode = {"task_id": task_id, "episode_idx": episode_idx, "seed": seed}
        self._server_ms = []

    def episode_timing(self) -> list:
        """The server's own inference time (ms) of each query since the last reset, when it reports it."""
        return list(self._server_ms)

    @staticmethod
    def _decode(reply: dict) -> tuple[np.ndarray, int | None, dict]:
        reply = {(k.decode() if isinstance(k, bytes) else k): v for k, v in reply.items()}
        if "actions" not in reply:
            raise ValueError(f"policy server reply has no 'actions' (keys: {sorted(reply)})")
        actions = np.asarray(reply["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None]
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(f"policy server returned actions of shape {actions.shape}, expected (K, 7)")
        timing = _jsonable(reply.get("server_timing") or {})
        return actions, reply.get("num_valid"), timing

    def act(self, obs: Observation) -> ActionChunk:
        actions, num_valid, timing = self._decode(self.transport.request(encode(self.fmt, obs, self._episode)))
        self._server_ms.append(timing.get("infer_ms"))
        n = actions.shape[0] if num_valid is None else int(num_valid)
        return ActionChunk(actions=actions, num_valid=min(max(n, 1), actions.shape[0]),
                           aux={"server_infer_ms": timing.get("infer_ms")})

    def __call__(self, obs: Observation) -> ActionChunk:
        """Round-trip wall time: no CUDA sync, the model is not on this process's GPU."""
        t0 = self.clock()
        chunk = self.act(obs)
        return ActionChunk(actions=chunk.actions, num_valid=chunk.num_valid,
                           query_latency_s=self.clock() - t0, aux=chunk.aux)

    def memory_footprint(self) -> MemoryReport:
        return MemoryReport()

    def unload(self) -> None:
        self.transport.close()
