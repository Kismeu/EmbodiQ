"""CPU checks for SpatialVLA's WidowX observations, actions and paired shards."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodiq.batch import BatchQueue
from embodiq.core.leaderboard import build_leaderboard, build_report

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import resumable_batch as batch
import run_simpler_quant_eval as runner


@pytest.mark.parametrize("method", runner.shared.METHODS)
def test_simpler_quant_scope(method):
    policy = torch.nn.Module()
    for name in ("lm_head", "embed_tokens", "spatial_embed", "layernorm", "proj"):
        setattr(policy, name, torch.nn.Linear(256, 256))
    policy.small = torch.nn.Linear(255, 256)
    warmup = lambda: policy.proj(torch.ones(1, 256))
    assert runner.quantize(policy, method, calibrate_fn=warmup) == int(method != "fp16")
    for name, module in policy.named_children():
        assert isinstance(module, torch.nn.Linear) == (method == "fp16" or name != "proj")


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"fixture weights")
    queue = BatchQueue(tmp_path / "results")
    job = dict(id="widowx", model="SpatialVLA", benchmark="SIMPLER", suite="simpler_widowx",
               runner="tools/run_simpler_quant_eval.py", python=sys.executable, checkpoint=str(checkpoint),
               tasks_g0="widowx_spoon_on_towel,widowx_carrot_on_plate",
               tasks_g1="widowx_stack_cube,widowx_put_eggplant_in_basket",
               methods=list(runner.shared.METHODS), trials=6, out_dir=str(tmp_path / "runs"),
               report_json="results/closed_loop_spatialvla_simpler_n24_v1.json")
    trace = SimpleNamespace(seeds=[], closed=[], tasks=[], interrupt=False, queue=queue,
                            job=queue.enqueue([job])["jobs"][0], runs=tmp_path / "runs",
                            report=queue.resolve(job["report_json"]))

    class Env:
        def __init__(self, name):
            trace.tasks.append(name)
            trace.env = self
            self.name = name
            self.tid = runner.TASKS.index(name)

        def observation(self):
            return {"rgb": np.full((8, 12, 3), [self.seed, self.steps, self.tid], dtype=np.uint8)}

        def reset(self, *, seed, options):
            assert options == {"reconfigure": True}
            assert torch.initial_seed() == seed
            trace.seeds.append(seed)
            self.seed = seed
            self.steps = 0
            return self.observation(), {}

        def get_language_instruction(self):
            return f"{self.name} step {self.steps}"

        def step(self, action):
            assert action.dtype == np.float64
            # At step t the three most recent chunks predict x=t, t+10, t+20.
            w = np.exp(.8)
            offset = [0, 10 / (1 + w), (20 + 10 * w) / (1 + w + w ** 2)][min(self.steps, 2)]
            angle = 2 * np.pi / (3 * np.sqrt(3))
            np.testing.assert_allclose(action, [self.steps + offset, 2, 3, angle, angle, -angle,
                                                1 if self.steps else -1])
            self.steps += 1
            if trace.interrupt and self.seed == 43:
                queue.stop.touch()
                return self.observation(), 0, False, False, {}
            success = self.seed % 2 == 0 and self.steps == 2
            return self.observation(), 0, success, self.steps == 4, {"success": not success}

        def close(self):
            trace.closed.append(self.steps)

    class BatchFeature(dict):
        pass

    class Model(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, path, **kw):
            assert path == str(checkpoint)
            assert kw == dict(trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True)
            model = cls()
            model.proj = torch.nn.Linear(256, 256)
            return model

        def predict_action(self, inputs):
            assert not self.training and torch.is_inference_mode_enabled()
            self.proj(torch.ones(1, 256))
            assert isinstance(inputs, BatchFeature) and inputs["input_ids"].dtype == torch.long
            assert inputs["pixel_values"].dtype == inputs["intrinsic"].dtype == torch.bfloat16
            return inputs["input_ids"]

    class Processor:
        num_obs_steps = 2
        obs_delta = 2
        action_chunk_size = 3

        @classmethod
        def from_pretrained(cls, path, **kw):
            assert path == str(checkpoint)
            assert kw == dict(trust_remote_code=True, local_files_only=True)
            return cls()

        def __call__(self, *, images, text, unnorm_key, return_tensors, do_normalize):
            env = trace.env
            assert text == env.get_language_instruction()
            assert unnorm_key == "bridge_orig/1.0.0" and return_tensors == "pt" and not do_normalize
            steps = [max(0, env.steps - 2), env.steps] if hasattr(self, "num_obs_steps") else [env.steps]
            assert all(im.mode == "RGB" and im.size == (224, 224) for im in images)
            assert [im.getpixel((0, 0)) for im in images] == [(env.seed, step, env.tid) for step in steps]
            return BatchFeature(input_ids=torch.tensor([[env.steps]]), pixel_values=torch.ones(1, 3, 2, 2),
                                intrinsic=torch.eye(3))

        def decode_actions(self, *, generation_outputs, unnorm_key):
            assert unnorm_key == "bridge_orig/1.0.0"
            step = generation_outputs.item()
            return {"actions": np.array([[step + 11 * i, 2, 3, np.pi / 2, np.pi / 2, 0, .95 if i else .5]
                                         for i in range(getattr(self, "action_chunk_size", 1))])}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "simpler_env", SimpleNamespace(make=Env))
    monkeypatch.setitem(sys.modules, "simpler_env.utils.env.observation_utils",
                        SimpleNamespace(get_image_from_maniskill2_obs_dict=lambda env, obs: obs["rgb"]))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoProcessor=Processor, AutoModel=Model))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["runner", *map(str, argv)])
        runner.main()

    def workers(commands, queue, lease):
        for cmd, env in commands:
            if "--tasks" in cmd:
                assert cmd[cmd.index("--gpu-label") + 1] == env["CUDA_VISIBLE_DEVICES"]
            run(*cmd[2:])

    monkeypatch.setattr(batch, "run_processes", workers)
    trace.run = run
    trace.processor = Processor
    return trace


def test_simpler_interrupt_then_aggregate_and_promote(simulated):
    t = simulated
    args = ["--checkpoint", t.job["checkpoint"], "--out", t.runs / "fp16", "--tasks", t.job["tasks_g1"],
            "--gpu-label", 1, "--stop-file", t.queue.stop]
    t.interrupt = True
    with pytest.raises(SystemExit) as exc:
        t.run(*args)
    assert exc.value.code == 130 and t.closed == [25]
    path = t.runs / "fp16/simpler_widowx/gpu1_task2_results.json"
    first = json.loads(path.read_text())
    assert first["partial"] and first["total_episodes"] == 1
    assert first["task_id"] == 2 and first["policy"]["chunk_size"] == 3
    assert first["protocol"]["replan_steps"] == 1 and first["protocol"]["binarize_gripper"]
    rgb = np.full((8, 12, 3), [42, 0, 2], dtype=np.uint8)
    assert first["episodes"][0]["aux"] == {"env_id": "widowx_stack_cube",
                                          "initial_state_sha256": hashlib.sha256(rgb.tobytes() + b"42").hexdigest()}
    assert t.queue.progress(t.job)["partial_tasks"] == {"widowx_stack_cube": 1}
    with pytest.raises(ValueError, match="incomplete"):
        t.run("--out", t.runs, "--aggregate-report", t.report)
    assert not t.report.exists()

    t.queue.stop.unlink()
    t.interrupt = False
    t.run(*args)
    assert t.seeds == [42, 43, 43, 44, 45, 46, 47] + list(range(42, 48))
    doc = json.loads(path.read_text())
    assert not doc["partial"] and doc["episodes"][0] == first["episodes"][0]
    assert [ep["n_queries"] for ep in doc["episodes"]] == [2, 4] * 3
    assert "spatial_embed" in doc["quant"]["excluded_modules"]

    for method in t.job["methods"]:
        t.job["current_method"] = method
        batch.evaluate_method(t.queue, t.job, method, None)
        assert t.queue.progress(t.job)["episodes_done"] == 24
    assert len(t.seeds) == 10 * 24 + 1 + 4 * 2  # One interruption and eight unscored warmups.
    assert t.tasks[-4:] == list(runner.TASKS)
    raw = json.loads(t.report.read_text())
    assert (raw["schema"], raw["benchmark"], raw["task_suite"], raw["model"]) == (
        "closed_loop_v1", "SIMPLER", "simpler_widowx", "spatialvla")
    assert raw["tasks"] == [0, 1, 2, 3] and raw["trials_per_task"] == 6
    assert {row["env_id"] for row in raw["episode_rows"]} == set(runner.TASKS)
    assert set(raw["paired_comparisons"]) == set(t.job["methods"]) - {"fp16"}
    for paired in raw["paired_comparisons"].values():
        assert paired["validation"]["status"] == "VALID" and paired["n"] == 24
        assert paired["validation"]["checks"]["checkpoint_sha256"] == "match"
    for group in raw["groups"].values():
        assert group["suite_scores"] == {"simpler_widowx": {"n": 24, "success": 12, "sr": .5}}
    board = build_leaderboard(t.report.parent)
    assert board["errors"] == [] and board["reports"][0]["is_primary"]
    tab = next(tab for tab in board["suite_catalog"]["tabs"] if tab["id"] == "simpler")
    assert not tab["open_submission"] and tab["paired_sample_size"] == 24
    assert len(tab["rows"]) == 10
    assert all(row["model"] == "SpatialVLA" and row["suite_scores"]["simpler_widowx"]["sr"] == .5
               for row in tab["rows"])
    assert len(build_report(t.report.stem, t.report.parent)["episodes_manifest"]) == 24

    doc["episodes"][0]["aux"]["initial_state_sha256"] = "mismatch"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="initial state"):
        t.run("--out", t.runs, "--aggregate-report", t.report)
    assert json.loads(t.report.read_text()) == raw


def test_simpler_defaults_and_step_limit(simulated, monkeypatch):
    t = simulated
    monkeypatch.setitem(sys.modules, "cv2", None)
    for attr in ("num_obs_steps", "obs_delta", "action_chunk_size"):
        monkeypatch.delattr(t.processor, attr)
    t.run("--checkpoint", t.job["checkpoint"], "--out", t.runs / "fp16", "--tasks", "widowx_spoon_on_towel",
          "--trials", 1, "--max-steps", 1)
    assert t.closed == [1]
    np.testing.assert_array_equal(runner.rotation_vector(np.zeros(3)), np.zeros(3))
    monkeypatch.setattr(runner.shared, "run_pending", lambda args, tasks, evaluate: vars(t).update(args=args, ids=tasks))
    t.run("--out", t.runs)
    assert t.ids == [0, 1, 2, 3] and t.args.checkpoint == "/workspace/emb_env/checkpoints/spatialvla-4b-bridge"
    assert (t.args.model, t.args.suite, t.args.benchmark) == ("spatialvla", "simpler_widowx", "simpler")
    assert (t.args.trials, t.args.max_steps, t.args.seed) == (6, 80, 42)
