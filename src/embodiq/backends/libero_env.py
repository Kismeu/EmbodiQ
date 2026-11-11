"""LIBERO environments without any model repository (for remote policies).

Each model repo vendors its own ``get_libero_env``; all of them build an
``OffScreenRenderEnv`` on the task's BDDL file with square cameras and then seed it.
This does the same from ``libero`` alone, so an evaluator with no model code can run
the protocol. Initial states, task descriptions and suites come from the shared
``PrismaticEnvFactory`` logic.
"""
from __future__ import annotations

import os

from embodiq.backends.prismatic_env import PrismaticEnvFactory

DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]   # no motion, gripper open (every repo's choice)


class LiberoEnvFactory(PrismaticEnvFactory):
    def __init__(self) -> None:
        super().__init__(model_family="remote")

    def make(self, suite: str, task_id: int, *, resolution: int = 256, seed: int = 0):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        task = self._suite(suite).get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
        env.seed(seed)
        return env, task.language

    def dummy_action(self) -> list[float]:
        return list(DUMMY_ACTION)
