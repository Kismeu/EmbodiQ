"""Remote policies: the wire codec, observation formats, RemotePolicy, and a real websocket round trip."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("msgpack")
from embodiq.core.types import CAM_AGENTVIEW, CAM_WRIST, Observation  # noqa: E402
from embodiq.remote import client as rc  # noqa: E402
from embodiq.remote import codec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def obs(t=0):
    rng = np.random.default_rng(t)
    img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    raw = {"robot0_eef_pos": np.array([0.1, 0.2, 0.3]), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
           "robot0_gripper_qpos": np.array([0.04, -0.04]), "agentview_image": img, "robot0_joint_pos": np.ones(7)}
    return Observation(images={CAM_AGENTVIEW: img, CAM_WRIST: img[::-1]}, proprio=np.arange(8, dtype=np.float32),
                       raw=raw, t=t, task_description="put the bowl on the plate")


def test_codec_round_trips_arrays_and_scalars_and_refuses_objects():
    msg = {"a": np.arange(12, dtype=np.float32).reshape(3, 4), "s": np.float64(2.5), "p": "x", "n": [1, 2]}
    out = codec.unpackb(codec.packb(msg))
    assert out["a"].dtype == np.float32 and (out["a"] == msg["a"]).all() and out["s"] == 2.5 and out["p"] == "x"
    with pytest.raises(ValueError):
        codec.packb({"o": np.array([object()])})


def test_openpi_format_matches_its_libero_client():
    o = obs()
    m = rc.encode("openpi_libero", o, {})
    assert set(m) == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    assert m["observation/image"].shape == (224, 224, 3) and m["observation/image"].dtype == np.uint8
    from PIL import Image
    expect = np.asarray(Image.fromarray(np.ascontiguousarray(o.images[CAM_AGENTVIEW][::-1, ::-1]))
                        .resize((224, 224), resample=Image.BILINEAR))
    assert (m["observation/image"] == expect).all()                 # rotated 180, bilinear to 224
    assert m["observation/state"].shape == (8,) and m["observation/state"].dtype == np.float64
    assert np.allclose(m["observation/state"][:3], [0.1, 0.2, 0.3]) and np.allclose(m["observation/state"][3:6], 0)


def test_embodiq_format_sends_raw_views_state_and_episode():
    m = rc.encode("embodiq", obs(3), {"task_id": 1, "episode_idx": 2, "seed": 42})
    assert m["images"][CAM_AGENTVIEW].shape == (256, 256, 3) and m["t"] == 3
    assert m["episode"] == {"task_id": 1, "episode_idx": 2, "seed": 42}
    assert "agentview_image" not in m["raw"] and m["raw"]["robot0_joint_pos"].shape == (7,)
    assert codec.unpackb(codec.packb(m))["state"].dtype == np.float32


def test_resize_with_pad_keeps_aspect_and_pads():
    img = np.full((100, 200, 3), 255, np.uint8)
    out = rc.resize_with_pad(img, 224, 224)
    assert out.shape == (224, 224, 3) and out[0, 0].sum() == 0 and out[112, 112].sum() == 3 * 255


class FakeTransport:
    def __init__(self, k=4, meta=None, num_valid=None):
        self.k, self.meta, self.num_valid, self.sent, self.closed = k, meta or {}, num_valid, [], False

    def connect(self):
        return self.meta

    def request(self, payload):
        self.sent.append(payload)
        reply = {"actions": np.tile(np.arange(7, dtype=np.float64), (self.k, 1)), "server_timing": {"infer_ms": 12.5}}
        if self.num_valid is not None:
            reply["num_valid"] = self.num_valid
        return codec.unpackb(codec.packb(reply))

    def close(self):
        self.closed = True


def test_remote_policy_learns_the_chunk_and_reports_round_trip_and_server_time():
    t = iter([0.0, 0.05])
    p = rc.RemotePolicy("ws://x", "embodiq", transport=FakeTransport(k=8, meta={"model_id": "m", "replan_steps": 4}),
                        clock=lambda: next(t))
    p.load()
    assert (p.spec.family, p.spec.model_id, p.spec.chunk_size, p.spec.default_replan_steps) == ("remote", "m", 8, 4)
    assert p.spec.extra["server_metadata"] == {"model_id": "m", "replan_steps": 4}
    p.reset(task_id=1, episode_idx=0, task_description="", seed=42)
    chunk = p(obs())
    assert chunk.actions.shape == (8, 7) and chunk.actions.dtype == np.float32 and chunk.num_valid == 8
    assert chunk.query_latency_s == 0.05 and p.episode_timing() == [12.5]
    assert p.transport.sent[-1]["episode"] == {"task_id": 1, "episode_idx": 0, "seed": 42}
    p.unload()
    assert p.transport.closed


def test_remote_policy_validates_replies_and_replan():
    with pytest.raises(ValueError, match="replan_steps"):
        rc.RemotePolicy("ws://x", transport=FakeTransport(k=2), replan_steps=5).load()
    p = rc.RemotePolicy("ws://x", transport=FakeTransport(k=6, num_valid=3))
    p.load()
    assert p.act(obs()).num_valid == 3

    class Bad(FakeTransport):
        def request(self, payload):
            return {"actions": np.zeros((4, 6))}
    with pytest.raises(ValueError, match=r"\(K, 7\)"):
        rc.RemotePolicy("ws://x", transport=Bad()).load()


@pytest.mark.parametrize("extra, message", [
    (["--model", "remote"], "requires --remote-uri"),
    (["--model", "remote", "--remote-uri", "ws://x", "--quant", "rtn"], "compressed where it is served"),
    (["--model", "remote", "--remote-uri", "ws://x"], "explicit --protocol"),
    (["--remote-uri", "ws://x"], "applies to --model remote only"),
])
def test_entry_rejects_inconsistent_remote_arguments(extra, message, capsys):
    from embodiq.entry import run_adapter
    with pytest.raises(SystemExit):
        run_adapter.main(["--suite", "libero_goal", "--out", "x"] + extra)
    assert message in capsys.readouterr().err


def _python_with_websockets():
    for candidate in (sys.executable, "/data/jyc/tools/anaconda3/envs/openvla/bin/python"):
        if Path(candidate).exists() and subprocess.run([candidate, "-c", "import websockets, msgpack"],
                                                       capture_output=True).returncode == 0:
            return candidate
    return None


def test_real_websocket_round_trip_with_the_bundled_server(tmp_path):
    python = _python_with_websockets()
    if python is None:
        pytest.skip("no interpreter with websockets")
    code = textwrap.dedent("""
        import socket, threading, time, numpy as np
        from embodiq.remote.server import serve
        from embodiq.remote.client import RemotePolicy
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        resets = []
        def infer(o):
            return {"actions": np.full((5, 7), float(o.get("t", 0)), np.float32)}
        threading.Thread(target=serve, args=(infer,), daemon=True,
                         kwargs=dict(host="127.0.0.1", port=port, metadata={"model_id": "toy", "replan_steps": 2},
                                     reset=resets.append)).start()
        p = RemotePolicy(f"ws://127.0.0.1:{port}", "embodiq")
        p.load()
        from embodiq.core.types import Observation
        img = np.zeros((256, 256, 3), np.uint8)
        p.reset(task_id=3, episode_idx=1, task_description="", seed=42)
        o = Observation(images={"agentview": img, "wrist": img}, proprio=np.zeros(8, np.float32), raw={}, t=7,
                        task_description="x")
        c = p(o)
        print(p.spec.model_id, p.spec.chunk_size, p.spec.default_replan_steps, c.actions[0, 0], len(resets),
              p.episode_timing()[0] is not None)
        p.unload()
    """)
    out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert out.returncode == 0, out.stderr[-1500:]
    assert out.stdout.split() == ["toy", "5", "2", "7.0", "2", "True"]   # probe + episode resets


def remote_config(tmp_path):
    from test_pipeline import config
    cfg = config(tmp_path)                                  # openvla on libero_spatial, fp16 + rtn
    cfg['models']['pi0-libero'] = {'family': 'remote', 'uri': 'ws://gpu-box:8000', 'format': 'openpi_libero',
                                   'replan_steps': 5, 'label': 'fp16'}
    return cfg


def remote_worker(cmd, env, log, **kwargs):
    """The fake evaluator, writing what --model remote records."""
    from test_pipeline import fake_worker
    remote = 'embodiq.entry.evaluate' in cmd and cmd[cmd.index('--model') + 1] == 'remote'
    code = fake_worker(cmd + ['--checkpoint', cmd[cmd.index('--remote-uri') + 1]] if remote else cmd, env, log, **kwargs)
    if remote:
        import json
        for f in Path(cmd[cmd.index('--out') + 1]).rglob('*_results.json'):
            d = json.loads(f.read_text())
            d['policy'].update(family='remote', model_id=cmd[cmd.index('--remote-model-id') + 1],
                               checkpoint=cmd[cmd.index('--remote-uri') + 1])
            d['quant'] = {'method': 'fp16', 'mode': 'server', 'scope': [], 'label': 'fp16'}
            f.write_text(json.dumps(d))
    return code


def test_pipeline_evaluates_a_named_remote_model_next_to_local_ones(tmp_path, monkeypatch):
    from embodiq import pipeline as p
    from test_pipeline import fake_bind
    monkeypatch.setattr(p, 'pipeline_preflight', lambda plan: [])
    monkeypatch.setattr(p, 'bind_inputs', fake_bind)
    monkeypatch.setattr(p, 'gpu_processes', lambda gpu: [])
    monkeypatch.setattr(p, 'run_child', remote_worker)
    root, _ = p.create_pipeline(remote_config(tmp_path), tmp_path / 'runs')
    plan = p.read(root / 'plan.json')
    remote = [j for j in plan['jobs'] if j['model'] == 'pi0-libero']
    assert [j['quant'] for j in remote] == ['fp16']                     # as served, no local compression
    assert remote[0]['family'] == 'remote' and remote[0]['checkpoint'] == 'ws://gpu-box:8000'
    assert not any(s['stage'] == 'resource' and s['model'] == 'pi0-libero' for s in plan['stages'])
    stage = next(s for s in plan['stages'] if s['stage'] == 'rollout' and s['job']['model'] == 'pi0-libero')
    cmd, _ = p.stage_command(root, plan, stage, 0)
    arg = lambda k: cmd[cmd.index(k) + 1]  # noqa: E731
    assert (arg('--model'), arg('--remote-uri'), arg('--remote-model-id'), arg('--remote-replan-steps')) == \
        ('remote', 'ws://gpu-box:8000', 'pi0-libero', '5')
    assert '--checkpoint' not in cmd and '--repo-root' not in cmd
    assert p.execute_pipeline(root) == 0
    doc = p.read(root / 'report/report.json')
    assert doc['complete'] and {(a['model'], a['method']) for a in doc['aggregates']} >= {('pi0-libero', 'fp16')}


def test_remote_model_config_rules():
    from embodiq.config import validate_config
    from embodiq.pipeline import prepare_config
    cfg = prepare_config(ROOT / 'configs/stage_fp16_rtn.json')
    cfg['models']['bad name'] = {'family': 'remote', 'uri': 'http://x'}
    cfg['models']['openvla2'] = {'family': 'remote', 'uri': 'ws://x', 'scopes': ['llm'], 'format': 'grpc'}
    errors = validate_config(cfg)
    assert any("'bad name'" in e for e in errors) and any('ws://' in e for e in errors)
    assert any('scopes must be empty' in e for e in errors) and any('format' in e for e in errors)
