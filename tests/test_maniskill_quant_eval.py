"""Exercise ManiSkill's batched RGB observations and the OpenVLA contract on CPU."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodiq.core.leaderboard import build_leaderboard, build_report

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_maniskill_quant_eval as runner


@pytest.mark.parametrize("method", runner.shared.METHODS)
def test_maniskill_quant_scope(method):
    policy = torch.nn.Module()
    for name in ("lm_head", "embed_tokens", "layernorm", "action_out_proj"):
        setattr(policy, name, torch.nn.Linear(256, 256))
    policy.small = torch.nn.Linear(255, 256)
    warmup = lambda: policy.action_out_proj(torch.ones(1, 256))
    assert runner.quantize(policy, method, calibrate_fn=warmup) == int(method != "fp16")
    for name, module in policy.named_children():
        assert isinstance(module, torch.nn.Linear) == (method == "fp16" or name != "action_out_proj")


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    for index in (1, 2):
        (checkpoint / f"model-0000{index}-of-00002.safetensors").write_bytes(bytes([index]))
    runs = tmp_path / "runs"
    trace = SimpleNamespace(seeds=[], closed=[], tasks=[], stop=tmp_path / "stop", interrupt=False,
                            runs=runs, report=tmp_path / "results/closed_loop_openvla7b_maniskill3_n40_v1.json")

    class Env:
        def __init__(self, name):
            trace.tasks.append(name)
            self.unwrapped = self
            self.name = name

        def observation(self):
            rgb = torch.full((1, 4, 8, 3), self.seed, dtype=torch.uint8)
            if self.name == "PushCube-v1":
                return {"sensor_data": {"overhead": {"rgb": rgb[0].numpy()}}}
            return {"sensor_data": {"wrist": {"rgb": rgb * 0}, "base_camera": {"rgb": rgb}}}

        def reset(self, seed):
            trace.seeds.append(seed)
            self.seed = seed
            self.steps = 0
            return self.observation(), {}

        def get_state(self):
            return torch.tensor([[runner.TASKS.index(self.name), self.seed]], dtype=torch.float32)

        def step(self, action):
            self.steps += 1
            np.testing.assert_allclose(action, [1, 2, 3, 4, 5, 6, -.5])
            if trace.interrupt and self.seed == 43:
                trace.stop.touch()
                return self.observation(), 0, False, False, {}
            ok = self.seed == 42
            return self.observation(), 0, False, self.steps == 2, {"success": torch.tensor([ok])}

        def render(self):
            return torch.full((1, 256, 256, 3), self.seed, dtype=torch.uint8)

        def close(self):
            trace.closed.append(self.steps)

    def make(env_id, **kwargs):
        assert kwargs == dict(
            obs_mode="rgb", control_mode="pd_ee_delta_pose", render_mode="rgb_array",
            human_render_camera_configs={"width": 256, "height": 256}, num_envs=1,
        )
        return Env(env_id)

    class Model(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, path, **kw):
            assert path == str(checkpoint)
            assert kw == dict(trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16)
            model = cls()
            model.proj = torch.nn.Linear(256, 256)
            return model

        def predict_action(self, input_ids, pixel_values, unnorm_key, do_sample):
            assert not self.training and not do_sample
            assert input_ids.dtype == torch.long and pixel_values.dtype == torch.bfloat16
            assert unnorm_key == "maniskill_human:7.0.0"
            return np.array([1, 2, 3, 4, 5, 6, .25])

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kw):
            assert path == str(checkpoint)
            assert kw == dict(trust_remote_code=True, local_files_only=True)
            return cls()

        def __call__(self, prompt, image):
            instruction = runner.INSTRUCTIONS[trace.tasks[-1]]
            assert prompt == f"In: What action should the robot take to {instruction.lower()}?\nOut:"
            assert image.mode == "RGB" and image.size == (256, 256)
            assert image.getpixel((0, 0)) == (trace.seeds[-1],) * 3
            return {"input_ids": torch.tensor([[0]]), "pixel_values": torch.zeros(1, 3, 2, 2)}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "gymnasium", SimpleNamespace(make=make))
    monkeypatch.setitem(sys.modules, "mani_skill", SimpleNamespace(envs=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "mani_skill.envs", sys.modules["mani_skill"].envs)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForVision2Seq=Model, AutoProcessor=Processor))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["runner", "--checkpoint", str(checkpoint), "--trials", "2",
                                          "--stop-file", str(trace.stop), *map(str, argv)])
        runner.main()

    trace.run = run
    return trace


def test_maniskill_interrupt_then_aggregate_and_promote(simulated):
    t = simulated
    args = ["--quant", "fp16", "--out", t.runs / "fp16", "--tasks", "StackCube-v1,PullCube-v1", "--gpu-label", 1]
    t.interrupt = True
    with pytest.raises(SystemExit) as exc:
        t.run(*args)
    assert exc.value.code == 130 and t.closed == [25]
    path = t.runs / "fp16/tabletop_4tasks/gpu1_task2_results.json"
    first = json.loads(path.read_text())
    assert first["partial"] and first["total_episodes"] == 1
    assert first["episodes"][0]["aux"]["initial_state_sha256"] == hashlib.sha256(
        np.array([2, 42], dtype=np.float32).tobytes()).hexdigest()
    with pytest.raises(ValueError, match="incomplete"):
        t.run("--out", t.runs, "--aggregate-report", t.report)
    assert not t.report.exists()
    t.stop.unlink()
    t.interrupt = False
    t.run(*args)
    t.run("--out", t.runs / "fp16", "--tasks", "PickCube-v1,PushCube-v1")
    t.run("--out", t.runs / "rtn", "--quant", "rtn")
    t.run("--out", t.runs / "rtn", "--quant", "rtn", "--gpu-label", 1)
    assert t.seeds == [42, 43, 43] + [42, 43] * 7
    assert t.closed == [25] + [2] * 8
    assert t.tasks[-4:] == list(runner.TASKS)
    assert json.loads(path.read_text())["episodes"][0] == first["episodes"][0]

    t.run("--out", t.runs, "--aggregate-report", t.report)
    raw = json.loads(t.report.read_text())
    assert (raw["schema"], raw["benchmark"], raw["task_suite"], raw["model"]) == (
        "closed_loop_v1", "ManiSkill3", "tabletop_4tasks", "openvla-7b")
    assert raw["tasks"] == [0, 1, 2, 3] and raw["groups"]["rtn"]["sr"] == .5
    assert {row["env_id"] for row in raw["episode_rows"]} == set(runner.TASKS)
    paired = raw["paired_comparisons"]["rtn"]
    assert paired["validation"]["status"] == "VALID" and paired["n"] == 8
    assert paired["validation"]["checks"]["checkpoint_sha256"] == "match"
    board = build_leaderboard(t.report.parent)
    assert board["errors"] == [] and board["reports"][0]["is_primary"]
    tab = next(t for t in board["suite_catalog"]["tabs"] if t["id"] == "maniskill3")
    assert not tab["open_submission"] and tab["paired_sample_size"] == 8
    assert all(r["model"] == "OpenVLA-7B" and r["suite_scores"]["maniskill3_rigid"]["sr"] == .5 for r in tab["rows"])
    detail = build_report(t.report.stem, t.report.parent)
    assert len(detail["episodes_manifest"]) == 8
    assert {ep["task_description"] for ep in detail["episodes_manifest"]} == set(runner.INSTRUCTIONS.values())

    doc = json.loads(path.read_text())
    doc["episodes"][0]["aux"]["initial_state_sha256"] = "mismatch"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="initial state"):
        t.run("--out", t.runs, "--aggregate-report", t.report)
    assert json.loads(t.report.read_text()) == raw


def test_maniskill_defaults_and_step_limit(simulated, monkeypatch):
    t = simulated
    t.run("--out", t.runs / "fp16", "--tasks", "PushCube-v1", "--max-steps", 1)
    assert t.closed == [1]
    monkeypatch.setattr(runner.shared, "run_pending", lambda args, tasks, evaluate: vars(t).update(args=args, ids=tasks))
    monkeypatch.setattr(sys, "argv", ["runner", "--out", str(t.runs)])
    runner.main()
    assert t.ids == [0, 1, 2, 3] and t.args.checkpoint == "Juelg/openvla-7b-finetuned-maniskill"
    assert (t.args.trials, t.args.max_steps, t.args.seed) == (10, 100, 42)
