"""Build the frozen LIBERO-plus robustness subset from the LIBERO-plus checkout, statically.

    python3 -I tools/make_liberoplus_subset.py --plus "$EMB_ROOT/LIBERO-plus" \
        --libero "$EMB_ROOT/LIBERO" --out configs/benchmarks/liberoplus_subset_v1.json

Nothing of LIBERO-plus is imported or run: the task map and the classification are
read as data, the BDDL and init files are hashed. Per task the manifest records what
the evaluator needs and checks:

- the init-state file LIBERO-plus would use (``benchmark/__init__.py:get_task_init_states``
  maps a variant to its base task's file; object-layout variants have their own) and
  the index used (0: one trial per perturbed task, as LIBERO-plus prescribes);
- the instruction given to the policy: the BDDL's own ``:language``. LIBERO-plus
  builds ``task.language`` from the file name, which for non-language perturbations
  appends the perturbation id ("... view 0 0 100 2 352 initstate 0") -- a prompt leak.
  Language variants rewrite it; some object-layout variants rename the objects in it;
- category, difficulty and the base task (one of the original 10 per suite).

Selection: strata are suite x category x difficulty; each takes up to ``--per-stratum``
tasks in a fixed hash order, round-robin over base tasks so every base task is used.
Each task carries ``weight`` = stratum size / tasks taken, for whole-benchmark rates.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess

SCHEMA = "embodiq/liberoplus-subset/1"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SALT = "embodiq.liberoplus.subset.v1"
VIEW = re.compile(r"_view_(-?\d+)_(-?\d+)_(\d+)_(-?\d+)_(-?\d+)_initstate_(\d+)(?:_noise_(\d+))?$")
SUFFIX = re.compile(r"^(.*?)(_table_\d+|_tb_\d+|_light_\d+|_add_\d+|(?:_moved)?_level\d+_sample\d+"
                    r"|_language_\d+.*|_view_.*)$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_map(root: Path) -> dict:
    tree = ast.parse((root / "libero/libero/benchmark/libero_suite_task_map.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "libero_task_map":
            return ast.literal_eval(node.value)
    raise ValueError(f"no libero_task_map in {root}")


def bddl_language(path: Path) -> str:
    m = re.search(r"\(:language\s+(.*?)\)\s*\n", path.read_text())
    if not m:
        raise ValueError(f"no :language in {path}")
    return m.group(1).strip()


def init_file(suite: str, name: str) -> str:
    """The init-state file LIBERO-plus loads for a task (get_task_init_states)."""
    if "_language_" in name:
        return f"init_files/{suite}/{name.split('_language_')[0]}.pruned_init"
    if "_view_" in name:
        return f"init_files/{suite}/{name.split('_view_')[0]}.pruned_init"
    if "_add_" in name or "_level" in name:
        return f"init_files/libero_newobj/{suite}/{name}.pruned_init"
    base = re.sub(r"_(table|tb)_\d+", "", name).split("_light_")[0]
    return f"init_files/{suite}/{base}.pruned_init"


def catalog(plus: Path, libero: Path) -> list[dict]:
    plus_map, orig_map = task_map(plus), task_map(libero)
    classes = json.loads((plus / "libero/libero/benchmark/task_classification.json").read_text())
    lib = plus / "libero/libero"
    out = []
    for suite in SUITES:
        if len(classes[suite]) != len(plus_map[suite]):
            raise ValueError(f"{suite}: classification and task map differ in length")
        for task_id, entry in enumerate(classes[suite]):
            name = entry["name"]
            if plus_map[suite][task_id] != name:
                raise ValueError(f"{suite} task {task_id}: classification order differs from the task map")
            m = SUFFIX.match(name)
            base = m.group(1) if m else name
            if base not in orig_map[suite]:
                raise ValueError(f"{suite} task {task_id}: base task {base} is not an original LIBERO task")
            view = VIEW.search(name)
            bddl = lib / "bddl_files" / suite / ((name.split("_view_")[0] if view else name) + ".bddl")
            init = lib / init_file(suite, name)
            prompt = bddl_language(bddl)
            original = bddl_language(libero / "libero/libero/bddl_files" / suite / f"{base}.bddl")
            out.append({
                "suite": suite, "task_id": task_id, "name": name, "category": entry["category"],
                "difficulty": entry["difficulty_level"], "base_task": base,
                "base_task_id": orig_map[suite].index(base),
                "bddl": str(bddl.relative_to(lib)), "bddl_sha256": sha256(bddl),
                "init_file": str(init.relative_to(lib)), "init_sha256": sha256(init), "init_index": 0,
                "view": [int(x) for x in view.groups()[:5]] if view else None,
                "robot_init_variant": int(view.group(6)) if view else 0,
                "noise": int(view.group(7) or 0) if view else 0,
                # object-layout variants may rename objects in the instruction as well
                "prompt": prompt, "original_prompt": original, "prompt_changed": prompt != original})
    return out


def select(tasks: list[dict], per_stratum: int) -> list[dict]:
    def order(t):
        return hashlib.sha256(f"{SALT}:{t['suite']}:{t['name']}".encode()).hexdigest()
    strata = collections.defaultdict(list)
    for t in tasks:
        strata[(t["suite"], t["category"], "NA" if t["difficulty"] is None else str(t["difficulty"]))].append(t)
    chosen = []
    for key in sorted(strata):
        by_base = collections.defaultdict(list)
        for t in sorted(strata[key], key=order):
            by_base[t["base_task_id"]].append(t)
        bases = sorted(by_base, key=lambda b: order(by_base[b][0]))
        picked, rank = [], 0
        while len(picked) < min(per_stratum, len(strata[key])):
            for b in bases:
                if rank < len(by_base[b]) and len(picked) < per_stratum:
                    picked.append(by_base[b][rank])
            rank += 1
        for t in picked:
            chosen.append({**t, "stratum": list(key), "stratum_size": len(strata[key]),
                           "weight": len(strata[key]) / len(picked)})
    return sorted(chosen, key=lambda t: (SUITES.index(t["suite"]), t["task_id"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plus", type=Path, required=True, help="LIBERO-plus checkout")
    ap.add_argument("--libero", type=Path, required=True, help="original LIBERO checkout")
    ap.add_argument("--per-stratum", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tasks = catalog(args.plus, args.libero)
    chosen = select(tasks, args.per_stratum)
    commit = subprocess.run(["git", "-C", str(args.plus), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    doc = {"schema": SCHEMA, "name": f"liberoplus_subset_v1_k{args.per_stratum}", "liberoplus_commit": commit,
           "classification_sha256": sha256(args.plus / "libero/libero/benchmark/task_classification.json"),
           "per_stratum": args.per_stratum, "n_tasks_total": len(tasks), "trials_per_task": 1,
           "tasks": chosen}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    count = collections.Counter
    print(f"{len(chosen)} of {len(tasks)} tasks -> {args.out}")
    print("per suite", dict(count(t["suite"] for t in chosen)))
    print("per category", dict(count(t["category"] for t in chosen)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
