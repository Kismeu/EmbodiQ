"""CPU checks for the LeRobot runner without a checkpoint or a renderer."""
import hashlib
from contextlib import nullcontext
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_lerobot_quant_eval as runner


def test_molmo_071_loads_full_legacy_export_offline(tmp_path, monkeypatch):
    checkpoint = tmp_path / "molmoact2-libero"
    metadata = tmp_path / "molmoact2-libero-hf"
    checkpoint.mkdir()
    metadata.mkdir()
    fields = dict(type="molmoact2", model_dtype="bfloat16", enable_lora_vlm=False,
                  enable_lora_action_expert=False, train_action_expert_only=False, chunk_size=10,
                  n_action_steps=10, expected_max_action_dim=32, action_mode="both",
                  image_keys=["observation.images.image", "observation.images.wrist_image"])
    (checkpoint / "config.json").write_text(json.dumps(fields))
    weights = {"model.weight": torch.ones(3, 5), "model.bias": torch.zeros(3)}
    events = []

    class Policy(nn.Module):
        config_class = SimpleNamespace

        def __init__(self, config):
            super().__init__()
            self.config = config
            self._load_hf_model()

        def _apply_bfloat16_parameter_policy(self):
            assert torch.equal(self.model.weight, weights["model.weight"])
            events.append("strict load")

        def _override_loaded_max_action_horizon(self, n):
            events.append(n)

    def hf_config(path, local_files_only):
        assert path == str(metadata) and local_files_only
        return SimpleNamespace(add_action_expert=True, max_action_dim=32)

    def processors(cfg, pretrained_path, preprocessor_overrides):
        assert pretrained_path == str(checkpoint)
        assert preprocessor_overrides["molmoact2_pack_inputs"] == {
            "checkpoint_path": str(metadata), "action_mode": "continuous",
        }
        return dict, lambda x: x

    factory = SimpleNamespace(get_policy_class=lambda model: Policy, make_pre_post_processors=processors)
    hf = SimpleNamespace(HFMolmoAct2Config=SimpleNamespace(from_pretrained=hf_config),
                         MolmoAct2ForConditionalGeneration=lambda config: nn.Linear(5, 3))
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(sys.modules, "lerobot.policies.molmoact2.modeling_molmoact2", hf)
    monkeypatch.setitem(sys.modules, "accelerate", SimpleNamespace(init_empty_weights=nullcontext))
    monkeypatch.setitem(sys.modules, "draccus", SimpleNamespace(decode=lambda cls, data: cls(**data)))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=lambda path, device: weights))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = SimpleNamespace(checkpoint=str(checkpoint), model="molmoact2", quant="smoothquant")
    policy, spec, _ = runner.load_policy(args)
    assert events == ["strict load", 10] and policy.config.train_mode_vlm == "fft"
    assert policy.config.inference_action_mode == "continuous" and not policy.config.enable_inference_cuda_graph
    assert spec.torch_dtype == "bfloat16" and spec.default_replan_steps == 10
    assert json.loads((checkpoint / "config.json").read_text()) == fields
    del weights["model.bias"]
    with pytest.raises(RuntimeError, match="Missing key"):
        runner.load_policy(args)


@pytest.mark.parametrize("method", runner.shared.METHODS)
@pytest.mark.parametrize("width", [256, 257])
def test_linear_selection_and_inference(method, width):
    torch.manual_seed(17)
    policy = nn.Module()
    policy.block = nn.Sequential(nn.Linear(width, 256), nn.Linear(256, 255))
    for key in ("lm_head", "embed_tokens", "layernorm", "action_out_proj"):
        setattr(policy, key, nn.Linear(256, 256))
    x = torch.randn(2, 3, width)
    expected = policy.block(x)
    assert runner.quantize(policy, method, calibrate_fn=lambda: policy.block(x)) == int(method != "fp16")
    assert all(isinstance(m, nn.Linear) for k, m in policy.named_children() if k != "block")
    assert isinstance(policy.block[1], nn.Linear)
    assert policy.block[0].weight.dtype == x.dtype
    actual = policy.block(x)
    if method == "fp16":
        assert torch.equal(actual, expected)
    else:
        assert not isinstance(policy.block[0], nn.Linear)
        assert 0 < (actual - expected).norm() / expected.norm() < 0.2


@pytest.mark.parametrize("model, display", [("pi05", "π0.5"), ("xvla", "X-VLA"), ("pi0_fast", "π0-FAST"),
                                             ("pi0", "π0"), ("smolvla", "SmolVLA"), ("molmoact2", "MolmoAct2")])
def test_paired_rollout_resume_and_portable_report(tmp_path, monkeypatch, model, display):
    cameras = ["observation.images.camera1", "observation.images.camera2"]
    if model == "pi0_fast":
        cameras = ["observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb"]
    if model == "molmoact2":
        cameras = ["observation.images.image", "observation.images.wrist_image"]
    empty = "observation.images.empty_camera_0"
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    obs = {"agentview_image": image, "robot0_eye_in_hand_image": 255 - image,
           "robot0_eef_pos": [1, 2, 3], "robot0_eef_quat": [0, 0, 1, 0], "robot0_gripper_qpos": [4, 5]}
    states = np.array([[1, 2], [3, 4]], dtype=np.float32)
    seeds = []

    class Policy(nn.Module):
        config = SimpleNamespace(image_features=[*cameras, empty], chunk_size=4, n_action_steps=2)

        @classmethod
        def from_pretrained(cls, checkpoint):
            policy = cls()
            policy.proj = nn.Linear(256, 256)
            return policy

        def reset(self):
            self.steps = 0

        def select_action(self, batch):
            assert batch["task"] == "open drawer"
            if model == "molmoact2":
                assert self.config.inference_action_mode == "continuous"
            assert empty not in batch and "observation.images.empty_camera_1" not in batch
            if model == "pi0_fast":
                assert self.config.validate_action_token_prefix is False
                assert self.config.max_decoding_steps == 64
            assert batch["observation.state"].tolist() == pytest.approx([1, 2, 3, 0, 0, np.pi, 4, 5])
            for key, img in zip(cameras, (image, 255 - image)):
                expected = torch.from_numpy(img.copy()).flip((0, 1)).permute(2, 0, 1).float() / 255
                torch.testing.assert_close(batch[key], expected)
            self.steps += 1
            action = torch.tensor([0, 0, 0, 0, 0, 0, -0.25])
            return action if self.steps == 1 else action[None]

    class PI0FastPolicy(Policy):
        visual = SimpleNamespace(type="VISUAL", shape=(3, 6, 6))
        config = SimpleNamespace(input_features={
            "observation.state": SimpleNamespace(type="STATE"), cameras[0]: visual, empty: visual,
            cameras[1]: visual, "observation.images.empty_camera_1": visual,
        }, chunk_size=4, n_action_steps=2, dtype=torch.bfloat16)

    class MolmoAct2Policy(Policy):
        config = SimpleNamespace(image_keys=cameras, n_action_steps=2, model_dtype="bfloat16",
                                 inference_action_mode=None)

    class XVLAPolicy(Policy):
        config = SimpleNamespace(image_features=[*cameras, "observation.images.empty_camera_0"],
                                 chunk_size=4, n_action_steps=2, action_mode="ee6d")

        def select_action(self, batch):
            assert batch["task"] == ["open drawer"] and batch["observation.state"].shape == (1, 20)
            return torch.zeros(1, 20)

    def xvla_pre(batch):
        assert batch[empty].shape == (1, 3, 2, 2) and not batch[empty].any()
        eef = batch["observation.robot_state"]["eef"]
        assert eef["pos"].tolist() == [[1, 2, 3]] and eef["mat"].shape == (1, 3, 3)
        for key, img in zip(cameras, (image, 255 - image)):
            expected = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
            torch.testing.assert_close(batch[key], expected)
        return {"observation.state": torch.zeros(1, 20), "task": batch["task"]}

    def xvla_post(batch):
        assert batch["action"].shape == (1, 20)
        return {"action": torch.tensor([[0, 0, 0, 0, 0, 0, 1.0]])}

    class Env:
        def seed(self, seed):
            seeds.append(seed)

        def reset(self):
            self.steps = 0
            self.robots = [SimpleNamespace(controller=SimpleNamespace(use_delta=True, ee_ori_mat=np.eye(3)))]

        def set_init_state(self, state):
            np.testing.assert_array_equal(state, states[(seeds[-1] - 42) % 2])
            return obs

        def step(self, action):
            self.steps += 1
            absolute = model == "xvla" and self.steps > 10
            assert self.robots[0].controller.use_delta == (not absolute)
            grip = 1 if absolute else -0.25
            assert list(action) == [0] * 6 + [-1 if self.steps <= 10 else grip]
            return obs, 0, self.steps == 13, {}

        def check_success(self):
            return self.steps == 13 and seeds[-1] == 42

        def close(self):
            assert self.steps == 13

    suite = SimpleNamespace(get_task=lambda tid: SimpleNamespace(language="open drawer"),
                            get_task_init_states=lambda tid: states, get_task_bddl_file_path=lambda tid: "task.bddl")
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {s: lambda: suite for s in runner.MAX_STEPS})
    classes = {"pi0": Policy, "pi05": Policy, "smolvla": Policy, "xvla": XVLAPolicy, "molmoact2": MolmoAct2Policy}
    factory = SimpleNamespace(get_policy_class=classes.__getitem__,
                              make_pre_post_processors=lambda cfg, **kw: (lambda x: x, lambda x: x))
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(sys.modules, "lerobot.policies.pi0_fast.modeling_pi0_fast",
                        SimpleNamespace(PI0FastPolicy=PI0FastPolicy))
    monkeypatch.setitem(sys.modules, "lerobot.policies.xvla.processor_xvla",
                        SimpleNamespace(make_xvla_libero_pre_post_processors=lambda: (xvla_pre, xvla_post)))
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(benchmark=benchmark))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=lambda **kw: Env()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["runner", *map(str, args)])
        runner.main()

    runs = tmp_path / "runs"
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"fixture weights")
    report = tmp_path / "results" / "paired.json"
    interrupted = runs / "fp16/libero_10/gpu5_task2_results.json"
    interrupted.parent.mkdir(parents=True)
    interrupted.write_text("{")
    for method in ("fp16", "rtn"):
        args = ["--model", model, "--checkpoint", checkpoint, "--tasks", "2,2", "--trials", 3,
                "--out", runs / method, "--quant", method]
        run(*args, "--gpu-label", 5)
        run(*args, "--gpu-label", 1)
    assert seeds == [42, 43, 44] * 2
    doc = json.loads((runs / "rtn/libero_10/gpu5_task2_results.json").read_text())
    assert doc["successes"] == 1 and doc["total_episodes"] == 3
    assert doc["schema_version"] == "embodiq/run_result/3"
    assert doc["protocol"]["binarize_gripper"] == (model == "xvla")
    assert doc["quant"]["quantized_layers"] == 1
    if model == "molmoact2":
        assert doc["policy"]["chunk_size"] == doc["protocol"]["replan_steps"] == 2
        assert doc["policy"]["torch_dtype"] == "bfloat16"
    assert doc["episodes"][0]["n_queries"] == 2 and doc["episodes"][0]["steps"] == 3
    assert doc["episodes"][0]["query_p50_ms"] > 0
    # Older completed tasks in the same cohort predate the benchmark field.
    baseline = json.loads(interrupted.read_text())
    baseline["protocol"].pop("benchmark")
    interrupted.write_text(json.dumps(baseline))
    run("--out", runs, "--aggregate-report", report)
    detail = build_report(report.stem, report.parent)
    assert detail["raw"]["paired_comparisons"]["rtn"] == compare_runs(runs / "fp16", runs / "rtn")
    assert detail["episodes_manifest"][2]["init_sha"] == hashlib.sha256(states[0].astype("float64").tobytes()).hexdigest()
    assert detail["task_breakdown"][0]["methods"]["rtn"]["n11"] == 1
    assert detail["raw"]["model"] == model
    assert build_leaderboard(report.parent)["filters"]["models"] == [display]

    # A second suite in the same directory must not enter the Long comparison.
    run(*args, "--suite", "libero_goal")
    run("--out", runs, "--aggregate-report", report)
    paired = json.loads(report.read_text())["paired_comparisons"]["rtn"]
    assert paired["validation"]["status"] == "VALID" and paired["n"] == 3
    assert paired["validation"]["checks"]["checkpoint_sha256"] == "match"

    weights.write_bytes(b"replaced weights")
    with pytest.raises(ValueError, match="Incompatible run"):
        run(*args)

    doc["episodes"][0]["aux"]["initial_state_sha256"] = "different"
    (runs / "rtn/libero_10/gpu5_task2_results.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="initial state"):
        run("--out", runs, "--aggregate-report", report)


@pytest.mark.parametrize("model", ["smolvla", "pi05"])
def test_liberoplus_uses_manifest_prompt_state_and_benchmark(tmp_path, monkeypatch, model):
    from embodiq.benchmarks import liberoplus as lp

    root = tmp_path / "plus"
    lib = root / "libero/libero"
    lib.mkdir(parents=True)
    (lib / "test.bddl").write_text("test")
    torch.save(np.array([[3.], [9.]]), lib / "states")
    entry = {
        "suite": "libero_10", "task_id": 1105, "name": "open_drawer_language_5",
        "prompt": "please open the drawer", "category": "Language Instructions",
        "bddl": "test.bddl", "bddl_sha256": hashlib.sha256(b"test").hexdigest(),
        "init_file": "states", "init_index": 1,
        "init_sha256": hashlib.sha256((lib / "states").read_bytes()).hexdigest(),
        "difficulty": 3, "base_task_id": 0, "stratum": [], "weight": 1,
    }
    manifest = tmp_path / "subset.json"
    manifest.write_text(json.dumps({"schema": lp.SCHEMA, "trials_per_task": 1, "tasks": [
        entry, {**entry, "suite": "libero_goal", "task_id": 12},
    ]}))
    active, states = [], []
    monkeypatch.setattr(lp, "activate", active.append)
    monkeypatch.setattr(lp, "check_active", lambda root: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Policy(nn.Module):
        config = SimpleNamespace(image_features=["observation.images.primary"], chunk_size=1, n_action_steps=1)

        @classmethod
        def from_pretrained(cls, checkpoint):
            assert active[-1] == root
            policy = cls()
            policy.proj = nn.Linear(256, 256)
            return policy

        def reset(self):
            pass

        def select_action(self, batch):
            assert batch["task"] == entry["prompt"]
            return torch.zeros(7)

    class Env:
        def seed(self, seed):
            assert seed == 42

        def reset(self):
            self.steps = 0

        def set_init_state(self, state):
            states.append(state.tolist())
            return {}

        def step(self, action):
            self.steps += 1
            obs = {"agentview_image": np.zeros((4, 4, 3), np.uint8), "robot0_eef_pos": [0] * 3,
                   "robot0_eef_quat": [0, 0, 0, 1], "robot0_gripper_qpos": [0, 0]}
            return obs, 0, self.steps == 11, {}

        def check_success(self):
            return True

        def close(self):
            assert self.steps == 11

    task = SimpleNamespace(name=entry["name"], problem_folder="libero_10", bddl_file="test.bddl")
    suite = SimpleNamespace(get_task={1105: task}.__getitem__)
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_10": lambda: suite})
    factory = SimpleNamespace(get_policy_class=lambda _: Policy, make_pre_post_processors=lambda *a, **k: (dict, lambda x: x))
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(benchmark=benchmark, get_libero_path=lambda _: str(lib)))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=lambda **kw: Env()))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["runner", "--benchmark", "liberoplus", "--benchmark-manifest",
                                          str(manifest), "--liberoplus-root", str(root), *map(str, argv)])
        runner.main()

    runs, report = tmp_path / "runs", tmp_path / "results/closed_loop_plus.json"
    for method in ("fp16", "rtn"):
        args = ["--model", model, "--checkpoint", "test", "--quant", method, "--out", runs / method]
        run(*args)  # Only the Long task, with one trial even without --trials.
        run(*args, "--tasks", 1105)
    assert states == [[9.], [9.]] and active == [root, root]
    with pytest.raises(SystemExit):
        run(*args, "--tasks", 12)
    with pytest.raises(SystemExit):
        run(*args, "--trials", 2)
    run("--out", runs, "--aggregate-report", report)
    data = json.loads(report.read_text())
    assert data["benchmark"] == "LIBERO-Plus" and data["trials_per_task"] == 1
    assert data["tasks"] == [1105] and data["paired_comparisons"]["rtn"]["n11"] == 1
    assert all(row["category"] == entry["category"] for row in data["episode_rows"])
    board = build_leaderboard(report.parent)
    tab = next(t for t in board["suite_catalog"]["tabs"] if t["id"] == "libero_plus")
    assert len(tab["rows"]) == 2 and tab["rows"][0]["suite_scores"][entry["category"]]["sr"] == 1
