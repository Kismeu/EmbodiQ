"""CPU checks for OpenVLA-OFT checkpoints and paired LIBERO runs."""
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodiq.core.compare import compare_runs
from embodiq.core.leaderboard import build_leaderboard, build_report

torch = pytest.importorskip("torch")
nn = torch.nn
from embodiq.quant.fp8 import FP8Linear
from embodiq.quant.vla_methods import HQQLinear, NF4Linear, QuaRotLinear, RTNLinear

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_openvla_oft_quant_eval as runner


def test_checkpoint_layout():
    with torch.device("meta"):
        projector = runner.ProprioProjector()
        head = runner.L1RegressionActionHead()
    layers = {"model.layer_norm1": (28672,), "model.fc1": (4096, 28672),
              "model.layer_norm2": (4096,), "model.fc2": (7, 4096)}
    for block in range(2):
        layers[f"model.mlp_resnet_blocks.{block}.ffn.0"] = (4096,)
        layers[f"model.mlp_resnet_blocks.{block}.ffn.1"] = (4096, 4096)
    for module, shapes in ((projector, {"fc1": (4096, 8), "fc2": (4096, 4096)}), (head, layers)):
        expected = {f"{name}.weight": shape for name, shape in shapes.items()}
        expected.update({f"{name}.bias": shape[:1] for name, shape in shapes.items()})
        assert {k: tuple(v.shape) for k, v in module.state_dict().items()} == expected


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "model-00001-of-00001.safetensors").write_bytes(b"backbone")
    stats = {"libero_10_no_noops": {"proprio": {"q01": [-2] * 8, "q99": [2] * 8}}}
    (root / "dataset_statistics.json").write_text(json.dumps(stats))
    for name, cls in (("proprio_projector", runner.ProprioProjector), ("action_head", runner.L1RegressionActionHead)):
        small = partial(cls, llm_dim=16)
        monkeypatch.setattr(runner, cls.__name__, small)
        state = {"module." + k: v for k, v in small().state_dict().items()}
        torch.save(state, root / f"{name}--123_checkpoint.pt")
    return root


def test_load_components_and_predict(checkpoint):
    projector = runner.load_component(checkpoint, "proprio_projector", runner.ProprioProjector, "cpu")
    head = runner.load_component(checkpoint, "action_head", runner.L1RegressionActionHead, "cpu")
    for name, module in (("proprio_projector", projector), ("action_head", head)):
        assert not module.training and all(p.dtype == torch.bfloat16 for p in module.parameters())
        saved = torch.load(checkpoint / f"{name}--123_checkpoint.pt", weights_only=True)
        for key, value in module.state_dict().items():
            torch.testing.assert_close(value, saved["module." + key].bfloat16())
    state = torch.randn(1, 8, dtype=torch.bfloat16)
    torch.testing.assert_close(projector(state), projector.fc2(nn.functional.gelu(projector.fc1(state))))
    hidden = torch.randn(1, 56, 16, dtype=torch.bfloat16)
    actions = head.predict_action(hidden)
    assert actions.shape == (1, 8, 7)
    m = head.model
    x = m.fc1(m.layer_norm1(hidden.reshape(1, 8, 112))).relu()
    for block in m.mlp_resnet_blocks:
        x = x + block.ffn[1](block.ffn[0](x)).relu()
    torch.testing.assert_close(actions, m.fc2(m.layer_norm2(x)))


def test_libero_gripper():
    actions = np.arange(56, dtype=np.float32).reshape(8, 7)
    actions[:, -1] = [0, 0.25, 0.49, 0.5, 0.51, 0.75, 1, 0]
    converted = runner.libero_actions(actions)
    np.testing.assert_array_equal(converted[:, :-1], actions[:, :-1])
    np.testing.assert_array_equal(converted[:, -1], [1, 1, 1, 0, -1, -1, -1, 1])


@pytest.mark.parametrize("method, layer", [
    ("fp16", nn.Linear), ("fp8", FP8Linear), ("rtn", RTNLinear),
    ("hqq", HQQLinear), ("nf4", NF4Linear), ("quarot", QuaRotLinear),
])
def test_quantize_backbone(method, layer):
    model = nn.Module()
    model.vision_backbone = nn.Sequential(nn.Linear(256, 256), nn.Linear(256, 255))
    for key in ("lm_head", "embed_tokens", "layernorm", "action_head", "proprio_projector"):
        setattr(model, key, nn.Linear(256, 256))
    model.bfloat16()
    assert runner.quantize(model, method) == int(method != "fp16")
    assert isinstance(model.vision_backbone[0], layer)
    assert isinstance(model.vision_backbone[1], nn.Linear)
    for name, module in model.named_children():
        if name != "vision_backbone":
            assert isinstance(module, nn.Linear) and module.weight.dtype == torch.bfloat16
    assert torch.isfinite(model.vision_backbone(torch.ones(1, 256, dtype=torch.bfloat16))).all()


def test_paired_closed_loop_and_report(checkpoint, tmp_path, monkeypatch):
    y, x = np.indices((256, 256), dtype=np.uint8)
    obs = {"agentview_image": np.stack((x, y, np.full_like(x, 10)), axis=-1),
           "robot0_eye_in_hand_image": np.stack((x, y, np.full_like(x, 20)), axis=-1)}
    obs.update(robot0_eef_pos=[-4, 1, 3], robot0_eef_quat=[0, 0, 0, 1], robot0_gripper_qpos=[-1, 0])
    states = np.array([[1, 2], [3, 4]], dtype=np.float32)
    seeds, queries = [], []

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(checkpoint) and kwargs == {"trust_remote_code": True, "local_files_only": True}
            return cls()

        def __call__(self, prompt, image):
            assert prompt == "In: What action should the robot take to open drawer?\nOut:"
            assert image.size == (224, 224)
            assert image.getpixel((0, 0))[:2] == (248, 248)
            assert image.getpixel((223, 223))[:2] == (7, 7)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).repeat(1, 2, 1, 1)
            return {"input_ids": torch.tensor([[image.getpixel((0, 0))[2]]]), "pixel_values": pixels}

    class Model(nn.Module):
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(checkpoint)
            assert kwargs == {"trust_remote_code": True, "local_files_only": True, "torch_dtype": torch.bfloat16}
            model = cls()
            model.vision_backbone = SimpleNamespace(set_num_images_in_input=lambda n: setattr(model, "views", n))
            model.proj = nn.Linear(256, 256, dtype=torch.bfloat16)
            return model

        def predict_action(self, input_ids, pixel_values, unnorm_key, proprio, proprio_projector, action_head, do_sample):
            assert self.views == 2 and not self.training and not do_sample
            assert unnorm_key == "libero_10_no_noops" and unnorm_key in self.norm_stats
            assert input_ids.tolist() == [[10]] and input_ids.dtype == torch.long
            assert pixel_values.shape == (1, 12, 224, 224) and pixel_values.dtype == torch.bfloat16
            assert pixel_values[0, 2::3, 0, 0].tolist() == [10, 10, 20, 20]
            np.testing.assert_allclose(proprio, [-1, 0.5, 1, 0, 0, 0, -0.5, 0])
            assert action_head.model.fc1.weight.dtype == proprio_projector.fc1.weight.dtype == torch.bfloat16
            queries.append(seeds[-1])
            actions = np.zeros((8, 7))
            actions[:, 0] = np.arange(8)
            actions[:, 6] = np.arange(8) % 2
            return actions, None

    class Env:
        def seed(self, seed):
            seeds.append(seed)

        def reset(self):
            self.steps = -10

        def set_init_state(self, state):
            np.testing.assert_array_equal(state, states[seeds[-1] - 12])
            return obs

        def step(self, action):
            if self.steps < 0:
                assert action == [0] * 6 + [-1]
            else:
                assert action[0] == self.steps % 8 and action[-1] == (-1) ** self.steps
            self.steps += 1
            return obs, 0, self.steps == 9, {}

        def check_success(self):
            return self.steps == 9 and seeds[-1] == 12

        def close(self):
            assert self.steps == 9

    suite = SimpleNamespace(get_task=lambda tid: SimpleNamespace(language="Open Drawer"),
                            get_task_init_states=lambda tid: states, get_task_bddl_file_path=lambda tid: "task.bddl")
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_10": lambda: suite})
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForVision2Seq=Model, AutoProcessor=Processor))
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(benchmark=benchmark))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=lambda **kw: Env()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["runner", *map(str, args)])
        runner.main()

    runs, report = tmp_path / "runs", tmp_path / "results/closed_loop_oft.json"
    for method in ("fp16", "rtn"):
        args = ["--checkpoint", checkpoint, "--tasks", 3, "--trials", 2, "--seed", 12,
                "--out", runs / method, "--quant", method]
        run(*args, "--gpu-label", 5)
        run(*args)
    assert seeds == [12, 13] * 2 and queries == [12, 12, 13, 13] * 2
    path = runs / "rtn/libero_10/gpu5_task3_results.json"
    doc = json.loads(path.read_text())
    policy = doc["policy"]
    assert doc["schema_version"] == "embodiq/run_result/3" and doc["quant"]["quantized_layers"] == 1
    assert policy["model_id"] == "openvla-oft" and policy["family"] == "openvla_oft"
    assert policy["chunk_size"] == policy["default_replan_steps"] == doc["protocol"]["replan_steps"] == 8
    assert doc["protocol"]["binarize_gripper"] and doc["successes"] == 1
    for ep, state in zip(doc["episodes"], states):
        assert ep["n_queries"] == 2 and ep["steps"] == 9 and ep["query_p50_ms"] > 0
        assert ep["aux"]["initial_state_sha256"] == hashlib.sha256(state.astype(np.float64).tobytes()).hexdigest()
    run("--out", runs, "--aggregate-report", report)
    raw = build_report(report.stem, report.parent)["raw"]
    assert raw["schema"] == "closed_loop_v1" and raw["model"] == "openvla_oft"
    assert raw["groups"]["rtn"]["sr"] == 0.5 and raw["groups"]["rtn"]["n"] == 2
    paired = raw["paired_comparisons"]["rtn"]
    assert paired == compare_runs(runs / "fp16", runs / "rtn")
    assert paired["validation"]["status"] == "VALID" and paired["validation"]["checks"]["checkpoint_sha256"] == "match"
    assert build_leaderboard(report.parent)["filters"]["models"] == ["OpenVLA-OFT"]

    (checkpoint / "action_head--123_checkpoint.pt").write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="Incompatible run"):
        run(*args)

    doc["episodes"][0]["aux"]["initial_state_sha256"] = "changed"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="initial state"):
        run("--out", runs, "--aggregate-report", report)
