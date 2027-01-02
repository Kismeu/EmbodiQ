"""CPU checks for LeRobot's PandaOmron inputs, actions and paired RoboCasa shards."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodiq.batch import BatchQueue
from embodiq.core.leaderboard import build_leaderboard

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import resumable_batch as batch
import run_robocasa_quant_eval as runner

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
NATIVE = {cam: f"observation.images.{cam}" for cam in CAMERAS}
NUMBERED = {cam: f"observation.images.camera{i}" for i, cam in enumerate(CAMERAS, 1)}
HORIZONS = {"CloseFridge": 900, "OpenDrawer": 750, "OpenCabinet": 1050, "CloseToasterOvenDoor": 450}


@pytest.mark.parametrize("method", runner.shared.METHODS)
def test_robocasa_quant_scope(method):
    policy = torch.nn.Module()
    for name in ("lm_head", "embed_tokens", "layernorm", "action_out_proj", "proj"):
        setattr(policy, name, torch.nn.Linear(256, 256))
    policy.small = torch.nn.Linear(255, 256)
    warmup = lambda: policy.proj(torch.ones(1, 256))
    assert runner.quantize(policy, method, calibrate_fn=warmup) == int(method != "fp16")
    for name, module in policy.named_children():
        assert isinstance(module, torch.nn.Linear) == (method == "fp16" or name != "proj")


def test_camera_keys_prefer_training_map_then_input_features(tmp_path):
    config = SimpleNamespace(input_features=dict.fromkeys(NUMBERED.values()))
    assert runner.camera_keys(tmp_path, config) == NUMBERED
    path = tmp_path / "train_config.json"
    path.write_text("{}")
    assert runner.camera_keys(tmp_path, config) == NUMBERED
    custom = {cam: f"observation.images.view{i}" for i, cam in enumerate(CAMERAS)}
    path.write_text(json.dumps({"rename_map": {NATIVE[c]: custom[c] for c in CAMERAS}}))
    assert runner.camera_keys(tmp_path, config) == custom


@pytest.mark.parametrize("bad", [np.zeros(11), np.zeros((2, 12)), np.full(12, np.nan), np.full(12, np.inf)])
def test_invalid_actions(bad):
    with pytest.raises(ValueError, match="finite 12D"):
        runner.action_dict(bad)


def test_defaults_and_missing_state_fields(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(runner.shared, "run_pending", lambda args, ids, evaluate: captured.update(vars(args), ids=ids))
    monkeypatch.setattr(sys, "argv", ["runner", "--out", str(tmp_path)])
    runner.main()
    assert captured["ids"] == [0, 1, 2, 3]
    assert captured["model"] == "smolvla" and captured["benchmark"] == "robocasa"
    assert captured["checkpoint"] == "/workspace/emb_env/checkpoints/smolvla-robocasa"
    assert captured["suite"] == "robocasa_single" and captured["seed"] == 42
    assert (captured["trials"], captured["max_steps"]) == (6, None)
    assert runner.TASKS == tuple(HORIZONS)
    state = runner.state_vector({"state.gripper_qpos": np.array([1., 2.])})
    assert state.dtype == np.float32
    np.testing.assert_array_equal(state, [0] * 14 + [1, 2])


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_reject_nonpositive_horizon(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(sys, "argv", ["runner", "--out", str(tmp_path), "--max-steps", limit])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def test_native_horizons_and_state_only_fallback(tmp_path, monkeypatch):
    # Never terminate early. Each task must reach its own registry horizon.
    obs = {f"video.{cam}": np.zeros((1, 1, 3), dtype=np.uint8) for cam in CAMERAS}

    def make(**kwargs):
        return SimpleNamespace(env=SimpleNamespace(get_ep_meta=dict), reset=lambda seed: (obs, {}),
                               step=lambda action: (obs, 0, False, False, {}), close=lambda: None)

    class Policy(torch.nn.Module):
        config = SimpleNamespace(input_features=NATIVE.values(), dtype="float32")

        def reset(self):
            pass

        def select_action(self, raw):
            return torch.zeros(12)

    cls = SimpleNamespace(from_pretrained=lambda path: Policy())
    factory = SimpleNamespace(get_policy_class=lambda model: cls,
                              make_pre_post_processors=lambda *a, **k: (dict, lambda a: a))
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(sys.modules, "robocasa.wrappers.gym_wrapper", SimpleNamespace(RoboCasaGymEnv=make))
    monkeypatch.setitem(sys.modules, "robocasa.utils.dataset_registry_utils",
                        SimpleNamespace(get_task_horizon=HORIZONS.__getitem__))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["runner", "--checkpoint", str(tmp_path), "--trials", "1", "--out", str(tmp_path)])
    runner.main()
    expected = hashlib.sha256(np.zeros(16, dtype=np.float32).tobytes() + b"42").hexdigest()
    for tid, (task, horizon) in enumerate(HORIZONS.items()):
        doc = json.loads((tmp_path / f"robocasa_single/gpu0_task{tid}_results.json").read_text())
        assert doc["protocol"]["max_steps"] is None
        episode, = doc["episodes"]
        assert episode["status"] == "timeout" and episode["steps"] == horizon
        assert episode["aux"] == {"env_id": task, "initial_state_sha256": expected}


@pytest.mark.parametrize("model,display", [("smolvla", "SmolVLA"), ("pi05", "π0.5")])
def test_robocasa_interrupt_resume_and_promote(tmp_path, monkeypatch, model, display):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"fixture weights")
    cameras = NUMBERED if model == "smolvla" else NATIVE
    if model == "smolvla":
        rename = {NATIVE[c]: NUMBERED[c] for c in CAMERAS}
        (checkpoint / "train_config.json").write_text(json.dumps({"rename_map": rename}))
    queue = BatchQueue(tmp_path / "results")
    job = next(j for j in batch.v7_expansion() if j["id"] == f"{model}_robocasa")
    job.update(python=sys.executable, checkpoint=str(checkpoint))
    job = queue.enqueue([job])["jobs"][0]
    runs, report = queue.resolve(job["out_dir"]), queue.resolve(job["report_json"])
    seeds, closed, resets = [], [], []
    interrupt = True

    def frame(index, step):
        # Asymmetric, negative-stride frames catch flips and swapped wrist/right views.
        jitter = int(job["current_method"] not in (None, "fp16"))
        return (np.arange(24, dtype=np.uint8).reshape(2, 4, 3) + 50 * index + step + jitter)[::-1]

    def expected_state(start):
        state = np.arange(start, start + 16, dtype=np.float32)
        return state[np.r_[7:14, 0:7, 14:16]] if model == "pi05" else state

    class Env:
        def __init__(self, env_name, seed, **kwargs):
            assert kwargs == dict(camera_widths=256, camera_heights=256, split="target", obj_registries=("lightwheel",))
            assert torch.initial_seed() == seed
            self.name, self.seed = env_name, seed
            self.draw = np.random.random()
            self.env = self
            self.sim = self

        def get_state(self):
            assert self.steps == 0
            return np.array([[runner.TASKS.index(self.name), self.seed]], dtype=np.float32)

        def get_ep_meta(self):
            return {"lang": f"please {self.name}"} if self.name != "OpenDrawer" else {}

        def observation(self):
            values = np.arange(16, dtype=np.float64) + self.seed + self.steps
            return {
                "state.base_position": values[:3], "state.base_rotation": values[3:7],
                "state.end_effector_position_relative": values[7:10],
                "state.end_effector_rotation_relative": values[10:14], "state.gripper_qpos": values[14:],
                **{f"video.{cam}": frame(i, self.steps) for i, cam in enumerate(CAMERAS)},
            }

        def reset(self, seed):
            assert torch.initial_seed() == seed == self.seed
            assert np.random.random() == self.draw  # Reseeded after constructing the kitchen.
            seeds.append((self.name, seed))
            self.steps = 0
            return self.observation(), {}

        def step(self, action):
            expected = np.arange(12, dtype=np.float32) + self.steps + .25
            base = ("base_motion", "control_mode")
            arm = ("end_effector_position", "end_effector_rotation", "gripper_close")
            keys, cuts = (arm + base, [3, 6, 7, 11]) if model == "pi05" else (base + arm, [4, 5, 8, 11])
            assert set(action) == {f"action.{key}" for key in keys}
            for key, part in zip(keys, np.split(expected, cuts)):
                assert action[f"action.{key}"].dtype == np.float32
                np.testing.assert_array_equal(action[f"action.{key}"], part)
            self.steps += 1
            if interrupt and self.seed == 43:
                queue.stop.touch()
                return self.observation(), 0, False, False, {}
            success = self.seed % 2 == 0 and self.steps == 3
            done = self.seed == 43 and self.steps == 4
            return self.observation(), 0, done, self.steps == 5, {"success": success}

        def close(self):
            closed.append(self.steps)

    class Policy(torch.nn.Module):
        config = SimpleNamespace(input_features=dict.fromkeys(cameras.values()), chunk_size=4, n_action_steps=2,
                                 dtype="bfloat16" if model == "pi05" else "float32")

        @classmethod
        def from_pretrained(cls, path):
            assert path == str(checkpoint)
            policy = cls()
            policy.proj = torch.nn.Linear(256, 256)
            return policy

        def reset(self):
            resets.append(seeds[-1])
            self.steps = 0

        def select_action(self, raw):
            assert not self.training and torch.is_inference_mode_enabled()
            self.proj(torch.ones(1, 256))
            name, seed = seeds[-1]
            assert raw["prompt"] == (f"please {name}" if name != "OpenDrawer" else name)
            state = raw["observation.state"]
            assert state.dtype == torch.float32
            np.testing.assert_array_equal(state.numpy(), expected_state(seed + self.steps))
            for i, key in enumerate(cameras.values()):
                expected = torch.from_numpy(frame(i, self.steps).copy()).permute(2, 0, 1).float() / 255
                torch.testing.assert_close(raw[key], expected)
            action = torch.arange(12) + self.steps
            self.steps += 1
            return action[None].bfloat16() if model == "pi05" else action.double()

    def processors(config, pretrained_path, preprocessor_overrides):
        assert config is Policy.config and pretrained_path == str(checkpoint)
        assert preprocessor_overrides == {"device_processor": {"device": "cpu"}}
        return lambda raw: dict(raw, prompt=raw["task"]), lambda action: action + .25

    factory = SimpleNamespace(get_policy_class={model: Policy}.__getitem__, make_pre_post_processors=processors)
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(sys.modules, "robocasa.wrappers.gym_wrapper", SimpleNamespace(RoboCasaGymEnv=Env))
    monkeypatch.setitem(sys.modules, "robocasa.utils.dataset_registry_utils",
                        SimpleNamespace(get_task_horizon=HORIZONS.__getitem__))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["runner", *map(str, argv)])
        runner.main()

    def workers(commands, queue, lease):
        for cmd, env in commands:
            if "--tasks" in cmd:
                assert cmd[cmd.index("--gpu-label") + 1] == env["CUDA_VISIBLE_DEVICES"]
            run(*cmd[2:])

    monkeypatch.setattr(batch, "run_processes", workers)
    with pytest.raises(SystemExit) as exc:
        run("--model", model, "--checkpoint", checkpoint, "--tasks", job["tasks_g1"], "--gpu-label", 1,
            "--stop-file", queue.stop, "--out", runs / "fp16")
    assert exc.value.code == 130 and closed == [3, 25]
    path = runs / "fp16/robocasa_single/gpu1_task2_results.json"
    first = json.loads(path.read_text())
    assert first["partial"] and first["total_episodes"] == 1 and first["task_id"] == 2
    physics = np.array([2, 42], dtype=np.float64)
    init_sha = hashlib.sha256(physics.tobytes() + expected_state(42).tobytes() + b"42").hexdigest()
    assert first["episodes"][0]["aux"] == {"initial_state_sha256": init_sha, "env_id": "OpenCabinet"}
    assert queue.progress(job)["partial_tasks"] == {"OpenCabinet": 1}
    with pytest.raises(ValueError, match="incomplete"):
        run("--out", runs, "--aggregate-report", report)

    queue.stop.unlink()
    interrupt = False
    with pytest.raises(ValueError, match="Incompatible run"):
        run("--model", model, "--checkpoint", checkpoint, "--tasks", "OpenCabinet",
            "--max-steps", 300, "--out", runs / "fp16")
    for method in job["methods"]:
        job["current_method"] = method
        batch.evaluate_method(queue, job, method, None)
        assert queue.progress(job)["episodes_done"] == 24
    # One unscored warmup per GPU for each of the four calibrated arms.
    assert resets == seeds and len(closed) == len(seeds) == 10 * 24 + 1 + 4 * 2
    assert seeds.count(("OpenCabinet", 42)) == 14 and seeds.count(("OpenCabinet", 43)) == 11
    doc = json.loads(path.read_text())
    assert not doc["partial"] and doc["episodes"][0] == first["episodes"][0]
    assert doc["protocol"]["max_steps"] is None
    assert doc["task_description"] == "please OpenCabinet"
    assert doc["policy"]["chunk_size"] == 4 and doc["protocol"]["replan_steps"] == 2
    assert [e["steps"] for e in doc["episodes"]] == [3, 4, 3, 5, 3, 5]
    assert [e["n_queries"] for e in doc["episodes"]] == [2, 2, 2, 3, 2, 3]
    raw = json.loads(report.read_text())
    assert (raw["benchmark"], raw["task_suite"], raw["model"]) == ("RoboCasa", "robocasa_single", model)
    assert raw["tasks"] == [0, 1, 2, 3] and raw["trials_per_task"] == 6
    assert all(row["env_id"] == runner.TASKS[row["task_id"]] for row in raw["episode_rows"])
    assert set(raw["paired_comparisons"]) == set(job["methods"]) - {"fp16"}
    for paired in raw["paired_comparisons"].values():
        assert paired["validation"]["status"] == "VALID" and paired["n"] == 24
        assert paired["validation"]["checks"]["checkpoint_sha256"] == "match"
    for group in raw["groups"].values():
        assert group["suite_scores"] == {"robocasa_single": {"n": 24, "success": 12, "sr": .5}}
    board = build_leaderboard(queue.root)
    assert not board["errors"]
    tab = next(tab for tab in board["suite_catalog"]["tabs"] if tab["id"] == "robocasa")
    assert not tab["open_submission"] and tab["paired_sample_size"] == 24 and len(tab["rows"]) == 10
    assert all(row["model"] == display and row["suite_scores"]["robocasa_single"]["sr"] == .5 for row in tab["rows"])

    monkeypatch.setattr(sys.modules["robocasa.utils.dataset_registry_utils"], "get_task_horizon", pytest.fail)
    short_args = ["--model", model, "--checkpoint", checkpoint, "--out", tmp_path / "short",
                  "--tasks", "CloseFridge", "--trials", 1]
    run(*short_args, "--max-steps", 1)
    short = json.loads((tmp_path / "short/robocasa_single/gpu0_task0_results.json").read_text())
    assert short["protocol"]["max_steps"] == 1 and closed[-1] == 1 and short["episodes"][0]["status"] == "timeout"
    with pytest.raises(ValueError, match="Incompatible run"):
        run(*short_args, "--max-steps", 2)

    doc["episodes"][0]["aux"]["initial_state_sha256"] = "mismatch"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="initial state"):
        run("--out", runs, "--aggregate-report", report)
    assert json.loads(report.read_text()) == raw
