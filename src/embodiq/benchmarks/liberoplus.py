"""LIBERO-plus (robustness perturbations of LIBERO) as a second benchmark, driven by a frozen subset.

LIBERO-plus replaces the ``libero`` package and reuses its suite names with ~2,500
perturbed tasks each, so it must never be the ``libero`` a v3 evaluation imports.
``activate()`` selects it for this process only: its checkout goes first on
``sys.path`` and ``LIBERO_CONFIG_PATH`` points at a config written for it (never
``~/.libero``, which the original LIBERO evaluations read). It must run before
anything imports ``libero``.

The subset manifest (``tools/make_liberoplus_subset.py``) is the single source of
what an episode is: which task, which init-state file and index (each verified by
sha256 here), and which instruction the policy gets -- the BDDL's own, not
``task.language``, which leaks the perturbation id into the prompt.

Checked on the real benchmark (2026-11-09): perturbations render as intended, except
"Robot Initial States". LIBERO-plus's ``set_init_state`` restores the base task's arm
joints, so every robot variant starts from the same pose; the variant only shifts the
controller's nullspace target, and after the settle steps the arm differs by up to
~0.25 rad per joint but the gripper by under 4 cm (LIBERO-plus's own evaluation makes the
same call). Small as that is, it is the hardest category for VLA-Adapter: 35% vs 98% clean.

Environment: ``env/setup_liberoplus.sh``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

SCHEMA = "embodiq/liberoplus-subset/1"
PROTOCOL = "liberoplus.v1"
CONFIG_DIR = Path(os.environ.get("EMBODIQ_LIBEROPLUS_CONFIG", Path.home() / ".cache/embodiq/liberoplus"))
TASK_FIELDS = ("category", "difficulty", "base_task_id", "name", "stratum", "weight")


def default_root() -> Path:
    return Path(os.environ.get("EMB_ROOT", "/data/jyc/space/Embodied AI")) / "LIBERO-plus"


def load_manifest(path: Path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not an {SCHEMA} manifest")
    keys = [(t["suite"], t["task_id"]) for t in doc["tasks"]]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path} lists a task twice")
    doc["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return doc


def activate(root: Path) -> None:
    """Make ``import libero`` resolve to the LIBERO-plus checkout at ``root``, for this process."""
    root = Path(root).resolve()
    if any(m == "libero" or m.startswith("libero.") for m in sys.modules):
        raise RuntimeError("libero is already imported: LIBERO-plus must be selected before that")
    lib = root / "libero/libero"
    if not (lib / "benchmark/task_classification.json").is_file():
        raise FileNotFoundError(f"not a LIBERO-plus checkout: {root}")
    if not (lib / "assets/scenes").is_dir():
        raise FileNotFoundError(f"LIBERO-plus assets missing: unzip assets.zip into {lib}")
    # LIBERO's __init__ prompts on stdin when its config is missing, so write it first
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config = "".join(f"{k}: {v}\n" for k, v in (
        ("assets", lib / "assets"), ("benchmark_root", lib), ("bddl_files", lib / "bddl_files"),
        ("datasets", root / "datasets"), ("init_states", lib / "init_files")))
    target = CONFIG_DIR / "config.yaml"
    if not target.is_file() or target.read_text() != config:
        tmp = target.with_name(f".config.{os.getpid()}.tmp")
        tmp.write_text(config)
        os.replace(tmp, target)
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG_DIR)
    sys.path.insert(0, str(root))
    # its sensor-noise code uses np.float_ (removed in NumPy 2; FastWAM's env has 2.x),
    # an alias of float64, so this restores the same dtype rather than changing behaviour
    if not hasattr(np, "float_"):
        np.float_ = np.float64


def check_active(root: Path) -> None:
    """After import: the libero in use is LIBERO-plus's, reading LIBERO-plus's files."""
    import libero.libero as lib
    from libero.libero import get_libero_path
    root = Path(root).resolve()
    for path in (lib.__file__, get_libero_path("bddl_files"), get_libero_path("init_states")):
        if root not in Path(path).resolve().parents:
            raise RuntimeError(f"libero resolves outside LIBERO-plus ({path}): refusing to label results LIBERO-plus")


class LiberoPlusEnvFactory:
    """A model's LIBERO env factory, with tasks, init states and prompts taken from the manifest."""

    def __init__(self, base, manifest: dict, root: Path):
        self.base, self.manifest, self.root = base, manifest, Path(root).resolve()
        self.tasks = {(t["suite"], t["task_id"]): t for t in manifest["tasks"]}
        self._checked = False

    def task_ids(self, suite: str) -> list[int]:
        return sorted(t for s, t in self.tasks if s == suite)

    def task(self, suite: str, task_id: int) -> dict:
        try:
            return self.tasks[(suite, task_id)]
        except KeyError:
            raise ValueError(f"{suite} task {task_id} is not in the subset manifest") from None

    def make(self, suite: str, task_id: int, *, resolution: int = 256, seed: int = 0):
        if not self._checked:
            check_active(self.root)
            self._checked = True
        entry = self.task(suite, task_id)
        task = self.base._suite(suite).get_task(task_id)
        if task.name != entry["name"]:
            raise ValueError(f"{suite} task {task_id} is {task.name}, the manifest says {entry['name']}")
        bddl = self.root / "libero/libero" / entry["bddl"]
        if hashlib.sha256(bddl.read_bytes()).hexdigest() != entry["bddl_sha256"]:
            raise ValueError(f"{bddl} changed since the manifest was frozen")
        # What every model repo's get_libero_env does (OffScreenRenderEnv on the task's BDDL,
        # square cameras, then seed), with the path as a string: LIBERO-plus parses it with
        # `in`, which FastWAM's pathlib.Path breaks. The name is the task's own, which for
        # camera / robot / noise variants is virtual ("<base>_view_..._initstate_...bddl"):
        # the env wrapper reads the perturbation from it and opens the base file checked above.
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        name = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=name, camera_heights=resolution, camera_widths=resolution)
        env.seed(seed)
        return env, entry["prompt"]

    def dummy_action(self):
        return self.base.dummy_action()

    def initial_state_path(self, suite: str, task_id: int) -> Path:
        return self.root / "libero/libero" / self.task(suite, task_id)["init_file"]

    def initial_states(self, suite: str, task_id: int, n: int) -> np.ndarray:
        """The manifest's one state: its file verified by sha256, a 1-D (single-state) file as one row."""
        import torch
        entry, path = self.task(suite, task_id), self.initial_state_path(suite, task_id)
        if n != 1:
            raise ValueError("LIBERO-plus runs one trial per perturbed task")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["init_sha256"]:
            raise ValueError(f"{path} changed since the manifest was frozen")
        states = np.asarray(torch.load(path, map_location="cpu", weights_only=False))
        if states.ndim == 1:
            states = states.reshape(1, -1)
        if states.ndim != 2 or not np.isfinite(states).all() or entry["init_index"] >= len(states):
            raise ValueError(f"invalid LIBERO-plus initial states in {path}")
        return states[entry["init_index"]:entry["init_index"] + 1]

    def task_description(self, suite: str, task_id: int) -> str:
        return self.task(suite, task_id)["prompt"]

    def episode_aux(self, suite: str, task_id: int) -> dict:
        entry = self.task(suite, task_id)
        return {"liberoplus": {k: entry[k] for k in TASK_FIELDS} | {"manifest_sha256": self.manifest["sha256"]}}

    def n_tasks(self, suite: str) -> int:
        return len(self.task_ids(suite))
