"""Benchmark adapters for native rollouts and external episode streams.

Use one benchmark per JSONL file. External runners yield
(suite, task_id, episode_idx, success) with stable integer task and episode IDs.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embodiq.core.result import TaskResult
    from embodiq.core.rollout import EnvFactory

Episode = tuple[str, int, int, bool]

LIBERO_SUITES = {
    'libero_spatial': 'Spatial', 'libero_object': 'Object', 'libero_goal': 'Goal', 'libero_10': 'Long',
}
PLUS_CATEGORIES = {
    'Camera Viewpoints': '相机视角', 'Robot Initial States': '初态偏移', 'Language Instructions': '语言改写',
    'Light Conditions': '光照变化', 'Background Textures': '背景纹理', 'Objects Layout': '物体布局',
    'Sensor Noise': '传感器噪声',
}


@dataclass(frozen=True)
class BenchmarkSpec:
    """Report dimensions can be independent of the name of the evaluation suite."""
    label: str
    group: str
    subtitle: str
    columns: dict[str, str]
    template_hint: str = ''
    aliases: tuple[str, ...] = ()
    separate_suites: bool = False  # Different populations share the same axes (e.g. sim vs real).


BENCHMARK_CATALOG = {
    'libero': BenchmarkSpec(
        'LIBERO', 'populated', 'Spatial · Object · Goal · Long 共 40 个操作任务（完整协议：40 任务 × 50 种初态 = 2,000 局）',
        LIBERO_SUITES),
    'libero_plus': BenchmarkSpec('LIBERO-Plus', 'populated', '7 类环境与指令扰动鲁棒性', PLUS_CATEGORIES),
    'robodojo': BenchmarkSpec(
        'RoboDojo', 'unified_2026', '42 仿真 + 18 真机统一评测基准 (MMLab@HKU 等)',
        {'generalization': 'Generalization (泛化)', 'memory': 'Memory (记忆)', 'precision': 'Precision (精度)',
         'long_horizon': 'Long-Horizon (长程)', 'open_vocab': 'Open-Vocab (开放词汇)'},
        'robodojo_sim42 / robodojo_realeval18', separate_suites=True),
    'robolab120': BenchmarkSpec(
        'RoboLab-120', 'unified_2026', 'DROID 体系 120 任务多场景基准',
        {'pick_place': 'Pick & Place', 'articulated': 'Articulated', 'multi_step': 'Multi-Step'},
        'robolab_120', ('robolab',)),
    'simpler': BenchmarkSpec(
        'SIMPLER', 'sim2real', 'WidowX & Google Robot Real-to-Sim',
        {'simpler_widowx': 'WidowX', 'simpler_google_robot': 'Google Robot'},
        'simpler_widowx / simpler_google_robot'),
    'calvin': BenchmarkSpec(
        'CALVIN', 'sim2real', '长程 5 指令连续操作 (ABC→D)',
        {f'{i}_task': f'{i}-Task' for i in range(1, 6)}, 'calvin_abc_d'),
    'robotwin2': BenchmarkSpec(
        'RoboTwin 2.0', 'specialized', '双臂协作与强域随机化操作',
        {'robotwin2_easy': 'Easy', 'robotwin2_hard': 'Hard'},
        'robotwin2_easy / robotwin2_hard', ('robotwin',)),
    'robocasa': BenchmarkSpec(
        'RoboCasa', 'specialized', '程序化多厨房长程移动操作 (RoboCasa365)',
        {'robocasa_single': 'Single-Stage', 'robocasa_composite': 'Composite'},
        'robocasa_single / robocasa_composite'),
    'maniskill3': BenchmarkSpec(
        'ManiSkill3', 'specialized', 'GPU 并行接触密集与灵巧关节操作',
        {'maniskill3_rigid': 'Rigid', 'maniskill3_articulated': 'Articulated', 'maniskill3_dexterous': 'Dexterous'},
        'maniskill3_rigid / maniskill3_articulated', ('maniskill',)),
    'rlbench': BenchmarkSpec(
        'RLBench', 'specialized', '100+ Franka 多任务视觉抓取与工具操作',
        {'pick_place': 'Pick & Place', 'articulated': 'Articulated', 'tool_use': 'Tool Use'},
        'rlbench_18 / rlbench_100', separate_suites=True),
}


def benchmark_id(value: str | None) -> str | None:
    """Resolve display names, adapter names and prefixed suite identifiers."""
    token = re.sub(r'[^a-z0-9]', '', (value or '').lower())
    if token.startswith('liberoplus') or (value or '').lower().startswith('libero+'):
        return 'libero_plus'
    for key, spec in BENCHMARK_CATALOG.items():
        if token.startswith((key.replace('_', ''), *spec.aliases)):
            return key
    return None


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
    if name not in BENCHMARKS:
        key = benchmark_id(name)
        name = 'liberoplus' if key == 'libero_plus' else key or name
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
for _key in BENCHMARK_CATALOG:
    if _key not in ('libero', 'libero_plus'):
        register_benchmark(BenchmarkAdapter(_key))
