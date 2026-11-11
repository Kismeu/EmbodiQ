"""Serve a policy over the remote-policy protocol (openpi-compatible), for models outside EmbodiQ.

Wrap any callable ``infer(observation: dict) -> {"actions": (K, 7) array, ...}``::

    from embodiq.remote.server import serve
    serve(my_infer, port=8000, metadata={"model_id": "my-vla", "replan_steps": 5})

then evaluate it with ``run_adapter --model remote --remote-uri ws://host:8000``.
The observation is whatever the evaluator's ``--remote-format`` sends (see
``embodiq.remote.client``). ``reset(episode)``, if given, is called when an ``embodiq``
format observation starts a new episode.

``python -m embodiq.remote.server --local vla_adapter --suite libero_goal`` serves one of
EmbodiQ's own backends (full precision), which is how the remote path is checked against
the local one.
"""
from __future__ import annotations

import argparse
import asyncio
import http
import logging
import time
import traceback
from typing import Callable

from embodiq.remote import codec

log = logging.getLogger(__name__)


def serve(infer: Callable[[dict], dict], *, host: str = "0.0.0.0", port: int = 8000,
          metadata: dict | None = None, reset: Callable[[dict], None] | None = None) -> None:
    """Block serving ``infer``; one connection at a time per client, metadata first."""
    import websockets.asyncio.server as ws_server
    import websockets.frames

    async def handler(conn):
        await conn.send(codec.packb(metadata or {}))
        episode = None
        while True:
            try:
                obs = codec.unpackb(await conn.recv())
                if reset is not None and isinstance(obs, dict) and obs.get("episode") not in (None, episode):
                    episode = obs["episode"]
                    reset(episode)
                t0 = time.monotonic()
                reply = dict(infer(obs))
                reply["server_timing"] = {"infer_ms": 1000 * (time.monotonic() - t0)}
                await conn.send(codec.packb(reply))
            except websockets.ConnectionClosed:
                break
            except Exception:   # the client sees the traceback as a text frame (openpi convention)
                await conn.send(traceback.format_exc())
                await conn.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="policy error")
                raise

    def health(conn, request):
        if request.path == "/healthz":
            return conn.respond(http.HTTPStatus.OK, "OK\n")
        return None

    async def main():
        async with ws_server.serve(handler, host, port, compression=None, max_size=None,
                                   process_request=health) as server:
            await server.serve_forever()

    asyncio.run(main())


def local_policy(model: str, suite: str, checkpoint: str | None, repo_root: str | None, dataset_stats: str | None):
    """One of EmbodiQ's own backends at full precision, answering ``embodiq`` format observations."""
    from pathlib import Path

    import numpy as np

    from embodiq.core.types import Observation
    from embodiq.entry.run_adapter import EMB_ROOT, SUITE_TO_CKPT, CKPT_ROOT, policy_class

    repo = Path(repo_root) if repo_root else EMB_ROOT / {"openvla": "OpenVLA", "vla_adapter": "VLA-Adapter",
                                                           "fastwam": "FastWAM"}[model]
    ckpt = checkpoint or str(CKPT_ROOT / SUITE_TO_CKPT[suite])
    kwargs = {"repo_root": repo, "dataset_stats": Path(dataset_stats)} if model == "fastwam" else {}
    policy = policy_class(model, repo)(ckpt, suite, device_index=0, **kwargs)
    policy.load()

    def infer(obs: dict) -> dict:
        images = {k: np.asarray(v) for k, v in obs["images"].items()}
        # the backends read the camera images from the raw robosuite dict, under robosuite's names
        raw = {**dict(obs.get("raw") or {}), "agentview_image": images["agentview"],
               "robot0_eye_in_hand_image": images["wrist"]}
        o = Observation(images=images,
                        proprio=np.asarray(obs["state"], np.float32), raw=raw, t=int(obs.get("t", 0)),
                        task_description=obs["prompt"])
        chunk = policy.act(o)
        return {"actions": chunk.actions, "num_valid": int(chunk.num_valid)}

    def reset(episode: dict) -> None:
        if "task_id" not in episode:   # the probe and warm-up queries belong to no episode
            return
        policy.reset(task_id=int(episode["task_id"]), episode_idx=int(episode["episode_idx"]),
                     task_description="", seed=int(episode["seed"]))

    meta = {"model_id": policy.spec.model_id, "family": policy.spec.family, "checkpoint": str(ckpt),
            "replan_steps": policy.spec.default_replan_steps, "dtype": policy.spec.torch_dtype}
    return infer, reset, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="serve a policy over the remote-policy protocol")
    ap.add_argument("--local", required=True, choices=("vla_adapter", "openvla", "fastwam"),
                    help="serve one of EmbodiQ's backends (full precision)")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--repo-root")
    ap.add_argument("--dataset-stats")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--deterministic", action="store_true", help="deterministic CUDA algorithms (as the evaluator)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.deterministic:
        from embodiq.core import determinism
        determinism.enable()
    infer, reset, meta = local_policy(args.local, args.suite, args.checkpoint, args.repo_root, args.dataset_stats)
    print(f"serving {meta['model_id']} on ws://{args.host}:{args.port}", flush=True)
    serve(infer, host=args.host, port=args.port, metadata=meta, reset=reset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
