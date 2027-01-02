"""CPU rollouts that interrupt a real runner between two atomic writes."""
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodiq import quant_eval as shared

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_lerobot_quant_eval as lerobot
import run_openvla_oft_quant_eval as oft


@pytest.mark.parametrize("runner", [lerobot, oft])
@pytest.mark.parametrize("interrupt", [signal.SIGINT, signal.SIGTERM, "file", "crash"])
def test_interrupt_resume_at_first_unfinished_trial(tmp_path, monkeypatch, capsys, runner, interrupt):
    stop = tmp_path / "stop"
    out = tmp_path / "runs/fp16"
    path = out / "libero_10/gpu0_task4_results.json"
    writes, seeds, closed = [], [], []
    triggers = [interrupt]
    atomic = shared._atomic

    def record_write(target, doc):
        atomic(target, doc)
        writes.append(json.loads(target.read_text()))

    class Env:
        def seed(self, seed):
            seeds.append(seed)

        def reset(self):
            self.steps = -lerobot.SETTLE_STEPS

        def set_init_state(self, state):
            assert state[0] == seeds[-1]
            return {}

        def step(self, action):
            self.steps += 1
            if seeds[-1] == 43 and self.steps == 2 and triggers:
                assert json.loads(path.read_text())["total_episodes"] == 1
                trigger = triggers.pop()
                if trigger == "file":
                    stop.touch()
                elif trigger == "crash":
                    raise RuntimeError("simulated crash")
                else:
                    signal.raise_signal(trigger)
            return {}, 0, self.steps == 27, {}

        def check_success(self):
            return self.steps == 27 and seeds[-1] != 43

        def close(self):
            closed.append(self.steps)

    class Policy(torch.nn.Module):
        def __init__(self, *args):
            super().__init__()
            self.model = torch.nn.Linear(2, 2)

        def reset(self):
            pass

        def select_action(self, *args):
            return np.zeros(7)

    def evaluate(args, tasks):
        policy = Policy()
        spec = oft.PolicySpec(model_id=args.model, family=args.model, checkpoint=args.checkpoint,
                              cameras=("agentview",), env_resolution=256, uses_proprio=True,
                              chunk_size=2, default_replan_steps=2, gripper=oft.GripperConvention.ENV_NATIVE,
                              torch_dtype="float32")
        lerobot.run_tasks(args, tasks, spec, policy, policy.select_action, count=0,
                          protocol_name="lerobot.libero", excluded=lerobot.EXCLUDED)

    if runner is lerobot:
        monkeypatch.setattr(lerobot, "evaluate", evaluate)
    else:
        monkeypatch.setattr(oft, "OpenVLAOFT", Policy)
        monkeypatch.setattr(oft, "checkpoint_digest", lambda _: None)
    monkeypatch.setattr(shared, "_atomic", record_write)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    suite = SimpleNamespace(get_task=lambda tid: SimpleNamespace(language="put it down"),
                            get_task_init_states=lambda tid: [[42], [43], [44]],
                            get_task_bddl_file_path=lambda tid: "fake.bddl")
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_10": lambda: suite})
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(benchmark=benchmark))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=lambda **kw: Env()))

    def run(gpu=0):
        argv = ["runner", "--tasks", "4", "--checkpoint", "test", "--trials", "3", "--out", str(out),
                "--gpu-label", str(gpu), "--stop-file", str(stop)]
        if runner is lerobot:
            argv.extend(["--model", "smolvla"])
        monkeypatch.setattr(sys, "argv", argv)
        runner.main()

    handlers = [signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)]
    if interrupt == "crash":
        with pytest.raises(RuntimeError, match="simulated crash"):
            run()
    else:
        with pytest.raises(SystemExit) as error:
            run()
        assert error.value.code == 130
    assert handlers == [signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)]
    assert closed == [25 if interrupt == "file" else 2]
    first, = writes
    assert first["partial"] and not lerobot.task_complete(first)
    assert not lerobot.task_complete({**first, "partial": False})
    assert json.loads(path.read_text()) == first
    assert seeds == [42, 43]

    stop.touch()
    with pytest.raises(SystemExit) as error:
        run()
    assert error.value.code == 130 and seeds == [42, 43]
    stop.unlink()
    run(1)
    assert "Resuming task 4 from episode 1/3" in capsys.readouterr().out
    assert [doc["partial"] for doc in writes] == [True, True, False]
    assert [len(doc["episodes"]) for doc in writes] == [1, 2, 3]
    final = json.loads(path.read_text())
    assert list(path.parent.glob("*_results.json")) == [path]
    assert lerobot.task_complete(final) and not lerobot.task_complete({**final, "partial": True})
    assert final["episodes"][0] == first["episodes"][0]
    assert final["successes"] == 2 and final["start_time"] == first["start_time"]
    assert final["duration"] >= first["duration"]
    latency = final["metrics"]["latency"]
    assert latency["query_s"]["n"] == sum(ep["n_queries"] for ep in final["episodes"])
    assert latency["env_step_s_total"] == sum(ep["env_step_s_total"] for ep in final["episodes"])
    run()
    assert "Skipping completed" in capsys.readouterr().out
    assert len(writes) == 3 and seeds == [42, 43, 43, 44] and closed[-1] == 27


def test_partial_checkpoint_never_crosses_methods_or_seeds(tmp_path):
    path = tmp_path / "libero_10/gpu0_task3_results.json"
    doc = {"policy": {"family": "pi05", "checkpoint": "local"}, "quant": {"method": "hqq"},
           "task_id": 3, "task_suite": "libero_10", "partial": True, "total_episodes": 1,
           "protocol": {"seed_base": 42, "num_trials_per_task": 2}, "run": {"status": "ok"},
           "episodes": [{"episode_idx": 0, "seed": 42}]}
    shared._atomic(path, doc)
    args = SimpleNamespace(model="pi05", checkpoint="local", checkpoint_sha256=None, seed=42, quant="fp16",
                           suite="libero_10", benchmark="libero", gpu_label=0, out=tmp_path, trials=2)
    with pytest.raises(ValueError, match="Incompatible"):
        shared._pending(args, [3])
    args.quant, args.seed = "hqq", 99
    with pytest.raises(ValueError, match="Incompatible"):
        shared._pending(args, [3])
    assert json.loads(path.read_text()) == doc
