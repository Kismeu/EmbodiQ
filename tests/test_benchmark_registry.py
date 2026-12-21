import json

import pytest

from embodiq.benchmarks import liberoplus as lp
from embodiq.benchmarks.registry import BENCHMARKS, BenchmarkAdapter, get_benchmark, register_benchmark
from embodiq.core.compare import load_episodes
from embodiq.core.protocol import PROTOCOLS
from embodiq.core.result import TaskResult
from embodiq.core.types import EpisodeRecord, EpisodeStatus
from embodiq.ctl.cli import main
from test_rollout_error_surfacing import _spec


def test_native_factories_and_protocols(tmp_path, monkeypatch):
    from embodiq.backends.libero_env import LiberoEnvFactory
    from embodiq.backends.fastwam.env import FastWAMEnvFactory
    from embodiq.entry.run_adapter import env_factory

    libero, plus = get_benchmark("libero"), get_benchmark("liberoplus")
    assert isinstance(libero.factory(), LiberoEnvFactory)
    assert isinstance(env_factory("fastwam"), FastWAMEnvFactory)
    assert PROTOCOLS[libero.protocol].num_trials_per_task == 50
    assert PROTOCOLS[plus.protocol].num_trials_per_task == 1
    manifest = tmp_path / "subset.json"
    task = dict(suite="libero_goal", task_id=17, prompt="pick up the cup")
    manifest.write_text(json.dumps(dict(schema=lp.SCHEMA, tasks=[task])))
    activated = []
    monkeypatch.setattr(lp, "activate", activated.append)
    factory = plus.factory(manifest, tmp_path)
    assert activated == [tmp_path]
    assert isinstance(factory.base, LiberoEnvFactory)
    assert factory.task_ids("libero_goal") == [17]
    assert factory.task_description("libero_goal", 17) == task["prompt"]


@pytest.mark.parametrize("name", ["libero", "liberoplus"])
def test_task_results_follow_native_scoring(name, tmp_path):
    adapter = get_benchmark(name)
    task = TaskResult("libero_goal", 17, "pick", _spec(1, 1), adapter.protocol, {}, 0)
    task.episodes = [EpisodeRecord(i, s, 1, 1, 42) for i, s in enumerate(
        [EpisodeStatus.SUCCESS, EpisodeStatus.TIMEOUT, EpisodeStatus.POLICY_ERROR, EpisodeStatus.ENV_ERROR])]
    path = tmp_path / "episodes.jsonl"
    adapter.write_jsonl(path, [task])
    assert load_episodes(task.write(tmp_path)) == load_episodes(path)
    assert load_episodes(path) == {("libero_goal", 17, 0): True, ("libero_goal", 17, 1): False,
                                   ("libero_goal", 17, 2): False}


@pytest.mark.parametrize("name", ["simpler", "calvin"])
def test_external_stream_and_custom_adapter_reach_compare(name, tmp_path, monkeypatch, capsys):
    base, test = tmp_path / "base.jsonl", tmp_path / "test.jsonl"
    external = get_benchmark(name)
    assert external.factory is None
    external.write_jsonl(base, [("pick", 1, 0, True), ("pick", 1, 1, False)], method="fp16")
    monkeypatch.setitem(BENCHMARKS, name, external)

    def episodes(rows):
        for idx, reward in rows:
            yield "pick", 1, idx, reward > 0

    register_benchmark(BenchmarkAdapter(name, episodes))
    get_benchmark(name).write_jsonl(test, [(1, 1), (0, 0)], method="rtn")
    assert main(["compare", str(base), str(test), "--baseline-method", "fp16",
                 "--variant-method", "rtn", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["n"], result["n10"], result["n01"]) == (2, 1, 1)
