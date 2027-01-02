"""Load and validate managed experiment configurations.

The evaluator still accepts its existing CLI for compatibility.  This module
provides the stable configuration contract used by future ``run`` orchestration:
model adapters, quantizers and benchmarks are declared data, while execution
remains in the existing entry points.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from embodiq.quant.catalog import ACTIVATION_METHODS, STANDARD_METHODS

SCHEMA = "embodiq/experiment-config/1"
MODELS = {"openvla", "vla_adapter", "fastwam"}
METHODS = set(STANDARD_METHODS) | {"hsa"}
SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
AWQ_GENERATORS = {"vla_adapter", "openvla", "fastwam"}  # models with an automatic AWQ artifact generator
_SCOPE_KEYS = {"openvla": {"llm"}, "vla_adapter": {"llm", "vision_dino", "vision_siglip", "projector", "action_head"}, "fastwam": {"video_dit", "action_dit"}}
REMOTE_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
REMOTE_FORMATS = {"openpi_libero", "embodiq"}
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(value: Any) -> Any:
    defaults = {
        "EMB_ROOT": "/data/jyc/space/Embodied AI",
        "DATA_ROOT": "/data/jyc/data",
        "OPENVLA_ROOT": "/data/jyc/models",
    }
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), defaults.get(m.group(1), m.group(0))), value)
    if isinstance(value, list):
        return [_expand(x) for x in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _rooted(path: str | Path) -> Path:
    """A config path: absolute as given, else relative to the EmbodiQ checkout."""
    path = Path(_expand(str(path)))
    return (path if path.is_absolute() else Path(__file__).resolve().parents[2] / path).resolve()


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text()
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    elif path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("YAML configs require PyYAML; use JSON otherwise") from exc
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"unsupported config suffix: {path.suffix}")
    if not isinstance(data, dict):
        raise ValueError("experiment config must be a mapping")
    return _expand(data)


def validate_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if config.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    protocol = config.get("protocol")
    bench = config.get("benchmark", {})
    plus = bench.get("name") == "liberoplus"
    if plus:
        # robustness on a frozen LIBERO-plus subset (embodiq.benchmarks.liberoplus)
        if protocol != "liberoplus.v1" or config.get("trials_per_task") != 1:
            errors.append("the liberoplus benchmark runs protocol 'liberoplus.v1' with trials_per_task 1")
        if not bench.get("manifest"):
            errors.append("benchmark.manifest (a LIBERO-plus subset manifest) is required")
        if config.get("resource", {}).get("measure", False):
            errors.append("resource.measure must be false for liberoplus: efficiency does not depend on the scene")
    elif protocol != "unified.v3":
        errors.append("protocol must be 'unified.v3' for the formal matrix")
    suites = config.get("benchmark", {}).get("suites", [])
    if set(suites) - SUITES or not suites:
        errors.append(f"benchmark.suites must be drawn from {sorted(SUITES)}")
    profile = config.get("profile", "formal")
    if profile != "formal":
        errors.append("only formal evaluation is supported")
    if profile == "formal" and not plus and config.get("trials_per_task") != 50:
        errors.append("trials_per_task must be 50 for the formal matrix")
    if config.get("seed") != 42:
        errors.append("seed must be 42 for the frozen episode manifest")
    if bench.get("name") not in ("libero", "liberoplus"):
        errors.append("benchmark.name must be libero or liberoplus")
    if len(suites) != len(set(suites)):
        errors.append("benchmark.suites must not contain duplicates")
    models = config.get("models", {})
    remote = {n for n, row in models.items() if isinstance(row, dict) and row.get("family") == "remote"}
    if not models or set(models) - MODELS - remote:
        errors.append(f"models must be drawn from {sorted(MODELS)} or declare family 'remote'")
    for name in remote:
        # a policy served elsewhere (embodiq.remote): EmbodiQ applies no compression to it
        row = models[name]
        if name in MODELS or not REMOTE_NAME.fullmatch(name):
            errors.append(f"remote model name {name!r} must be lowercase [a-z0-9_.-] and not a built-in model")
        if not str(row.get("uri", "")).startswith(("ws://", "wss://")):
            errors.append(f"models.{name}.uri must be a ws:// or wss:// address")
        if row.get("format", "openpi_libero") not in REMOTE_FORMATS:
            errors.append(f"models.{name}.format must be one of {sorted(REMOTE_FORMATS)}")
        if row.get("scopes", []) != []:
            errors.append(f"models.{name}.scopes must be empty: a remote model is compressed where it is served")
    if remote and "fp16" not in config.get("enabled_methods", []):
        errors.append("remote models are evaluated as served, under method fp16: enable it")
    for family in set(models) & MODELS:
        row = models.get(family)
        if not isinstance(row, dict):
            errors.append(f"models.{family} is required")
            continue
        scopes = set(row.get("scopes", []))
        if scopes != _SCOPE_KEYS[family]:
            errors.append(f"models.{family}.scopes must equal {sorted(_SCOPE_KEYS[family])}")
    methods = config.get("enabled_methods", [])
    if not methods or set(methods) - METHODS:
        errors.append(f"enabled_methods must be drawn from {sorted(METHODS)}")
    if len(methods) != len(set(methods)):
        errors.append("enabled_methods must not contain duplicates")
    quant = config.get("quantization", {})
    for method in methods:
        row = quant.get(method)
        if not isinstance(row, dict) or row.get("method") != method:
            errors.append(f"quantization.{method} must declare method={method!r}")
    hsa = quant.get("hsa", {})
    if not hsa.get("enabled", False) and "hsa" in methods:
        # HSA can be listed as a reserved row, but must never be scheduled while
        # its implementation is pending.
        if hsa.get("status") != "pending_external_implementation":
            errors.append("disabled HSA must declare pending_external_implementation")
    generate = quant.get("awq", {}).get("generate", [])
    if not isinstance(generate, list) or set(generate) - AWQ_GENERATORS:
        errors.append(f"quantization.awq.generate must be drawn from {sorted(AWQ_GENERATORS)}")
    for method in methods:
        if quant.get(method, {}).get("kernel", "tinygemm") not in ("tinygemm", "triton"):
            errors.append(f"quantization.{method}.kernel must be tinygemm or triton")
    if not isinstance(config.get("runtime", {}).get("deterministic", False), bool):
        errors.append("runtime.deterministic must be true or false")
    budget = quant.get("rtn_mixed", {}).get("budget", 0.02)
    if "rtn_mixed" in methods and (not isinstance(budget, (int, float)) or not 0 < budget <= 0.2):
        errors.append("quantization.rtn_mixed.budget must be in (0, 0.2]")
    for method in ("awq", "hsa"):
        q = quant.get(method, {})
        if method in methods and q.get("enabled", False) and not (q.get("artifact_root") or q.get("artifact")):
            errors.append(f"quantization.{method}.artifact_root or artifact is required")
    if hsa.get("enabled", False):
        rho = hsa.get("rho", 0.01)
        if not isinstance(rho, (int, float)) or not 0 < rho <= 0.08:
            errors.append("quantization.hsa.rho must be in (0, 0.08]")
    return errors


def validate_file(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    errors = validate_config(config)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return config


def build_plan(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a validated config into executable model/method/suite jobs.

    Disabled methods are retained in the configuration for traceability but are
    never scheduled.  This is especially important for the current HSA pending
    row: it remains visible as a reserved method without producing fake jobs.
    """
    errors = validate_config(config)
    if errors:
        raise ValueError("invalid experiment config: " + "; ".join(errors))
    jobs: list[dict[str, Any]] = []
    suites = config["benchmark"]["suites"]
    plus_tasks = None
    if config["benchmark"]["name"] == "liberoplus":
        from embodiq.benchmarks.liberoplus import default_root, load_manifest
        manifest_path = _rooted(config["benchmark"]["manifest"])
        manifest = load_manifest(manifest_path)
        plus_tasks = {s: sorted(t["task_id"] for t in manifest["tasks"] if t["suite"] == s) for s in suites}
        plus_root = _rooted(config["benchmark"].get("root") or default_root())
    for family, model in config["models"].items():
        for method in config["enabled_methods"]:
            if model.get("family") == "remote" and method != "fp16":
                continue   # served as is: one condition per remote model, planned under "fp16"
            q = config["quantization"][method]
            if not q.get("enabled", True):
                continue
            if method == "hsa" and q.get("status") == "pending_external_implementation":
                continue
            for suite in suites:
                job = {
                    "model": family,
                    "suite": suite,
                    "quant": method,
                    "protocol": config["protocol"],
                    "seed": config["seed"],
                    "trials": config["trials_per_task"],
                    "checkpoint": model.get("checkpoints", {}).get(suite, model.get("checkpoint")),
                    "checkpoint_root": model.get("checkpoint_root"),
                    "dataset_stats": model.get("dataset_stats_by_suite", {}).get(suite, model.get("dataset_stats")),
                    "repo_root": model.get("repo_root"),
                    "scopes": model.get("scopes", []),
                    "artifact_root": q.get("artifact_root"),
                    "artifact": q.get("artifact"),
                    "hsa_rho": q.get("rho", 0.01) if method == "hsa" else None,
                    "fastwam_mode": config["runtime"].get("fastwam_mode", "first_frame"),
                    "task_ids": plus_tasks[suite] if plus_tasks is not None else list(range(10)),
                    "checkpoint_every": config.get("checkpoint_every", 1),
                    "save_videos": config.get("save_videos", False),
                    "record": config.get("record", "off"),
                }
                if method != "fp16" and q.get("kernel", "tinygemm") != "tinygemm":
                    job["kernel"] = q["kernel"]
                if config.get("runtime", {}).get("cuda_graphs") and family == "vla_adapter":
                    job["cuda_graphs"] = True   # implemented for VLA-Adapter; others run eagerly
                if config.get("runtime", {}).get("deterministic"):
                    job["deterministic"] = True
                if plus_tasks is not None:
                    job.update(benchmark="liberoplus", benchmark_manifest=str(manifest_path),
                               liberoplus_root=str(plus_root))
                if model.get("family") == "remote":
                    job.update(family="remote", checkpoint=model["uri"], checkpoint_root=None, repo_root=None,
                               dataset_stats=None, remote={"uri": model["uri"],
                                                          "format": model.get("format", "openpi_libero"),
                                                          "replan_steps": model.get("replan_steps"),
                                                          "label": model.get("label", "as-served")})
                    job.pop("cuda_graphs", None)
                if model.get("safe_weight_loading"):
                    job["safe_weight_loading"] = True
                if method in ACTIVATION_METHODS:
                    # The collector writes one layer-input file per checkpoint.
                    # Use the existing LIBERO-Long naming convention by default.
                    suffix = "long" if suite == "libero_10" else suite.removeprefix("libero_")
                    path = (q.get("calibration") or model.get("calibration_by_suite", {}).get(suite)
                            or f"results/{family}_{suffix}_calib_512.pt")
                    job["quant_calibration"] = str(_rooted(path))
                if method == "rtn_mixed":
                    # layers kept in bf16 are chosen by a select stage of the managed pipeline
                    job["keep_generate"] = True
                    job["keep_budget"] = q.get("budget", 0.02)
                    job["calibration_observations"] = q.get("calibration_observations",
                                                            "calib/observations_training_v1")
                if method == "awq" and family in q.get("generate", []):
                    # produced by a quantize stage of the managed pipeline, not provided
                    job["artifact_generate"] = True
                    job["calibration_observations"] = q.get("calibration_observations",
                                                            "calib/observations_training_v1")
                jobs.append(job)
    return jobs
