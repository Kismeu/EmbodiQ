"""Benchmark adapters for native rollouts and external episode streams.

Use one benchmark per JSONL file. External runners yield
(suite, task_id, episode_idx, success) with stable integer task and episode IDs.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embodiq.core.result import TaskResult
    from embodiq.core.rollout import EnvFactory

Episode = tuple[str, int, int, bool]


@dataclass(frozen=True)
class BenchmarkAdapter:
    name: str
    episodes: Callable[[Iterable], Iterable[Episode]] = iter
    factory: Callable[..., EnvFactory] | None = None
    protocol: str | None = None

    def write_jsonl(self, path, results, **metadata) -> None:
        """Stream scored episodes to embodiq compare, optionally tagged with model and method."""
        with Path(path).open("w", encoding="utf-8") as f:
            for suite, task, idx, success in self.episodes(results):
                row = dict(metadata, benchmark=self.name, suite=suite, task_id=int(task),
                           episode_idx=int(idx), success=bool(success))
                f.write(json.dumps(row) + "\n")


BENCHMARKS: dict[str, BenchmarkAdapter] = {}


def register_benchmark(adapter: BenchmarkAdapter | str):
    """Register an adapter or decorate a native-results to episodes iterator."""
    if isinstance(adapter, str):
        def register(episodes):
            BENCHMARKS[adapter] = BenchmarkAdapter(adapter, episodes)
            return episodes
        return register
    BENCHMARKS[adapter.name] = adapter


def get_benchmark(name: str) -> BenchmarkAdapter:
    return BENCHMARKS[name]


def _task_episodes(tasks: Iterable[TaskResult]) -> Iterable[Episode]:
    from embodiq.core.types import EpisodeStatus

    for task in tasks:
        for ep in task.episodes:
            if ep.counts_toward_success_rate:
                yield task.task_suite, task.task_id, ep.episode_idx, ep.status is EpisodeStatus.SUCCESS


def _libero(model="remote"):
    if model == "remote":
        from embodiq.backends.libero_env import LiberoEnvFactory
        return LiberoEnvFactory()
    if model == "fastwam":
        from embodiq.backends.fastwam.env import FastWAMEnvFactory
        return FastWAMEnvFactory()
    from embodiq.backends.prismatic_env import PrismaticEnvFactory
    return PrismaticEnvFactory()


def _liberoplus(manifest, root=None, model="remote"):
    """Call once per worker, before importing libero."""
    from embodiq.benchmarks import liberoplus as lp

    root = root or lp.default_root()
    subset = lp.load_manifest(manifest)
    lp.activate(root)
    return lp.LiberoPlusEnvFactory(_libero(model), subset, root)


register_benchmark(BenchmarkAdapter("libero", _task_episodes, _libero, "unified.v3"))
register_benchmark(BenchmarkAdapter("liberoplus", _task_episodes, _liberoplus, "liberoplus.v1"))
register_benchmark(BenchmarkAdapter("simpler"))
register_benchmark(BenchmarkAdapter("calvin"))
