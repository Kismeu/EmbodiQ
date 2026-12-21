"""Fixed-input diagnostics for registered layer builders and benchmark adapters."""
from copy import copy
from dataclasses import replace
import json

import torch

from embodiq.benchmarks.registry import get_benchmark
from embodiq.core.compare import compare_mappings, compare_sources, render_markdown as paired_table
from embodiq.core.latency_matrix import plan_latency_matrix, summarize_latency_matrix
from embodiq.quant.calib_probe import CalibDriftProbe
from embodiq.quant.factorial import _forward, kernel_conformance, module_factorial_replay
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantSpec


def _assemble(model, layers):
    """Copy only the module paths being replaced. Leave FP tensors shared."""
    root = copy(model)
    root._modules = model._modules.copy()
    for path, layer in layers.items():
        parent, source = root, model
        *parts, leaf = path.split(".")
        for part in parts:
            source = source._modules[part]
            if parent._modules[part] is source:
                child = copy(source)
                child._modules = source._modules.copy()
                parent._modules[part] = child
            parent = parent._modules[part]
        parent._modules[leaf] = layer
    return root


def _calibrate(model, layers, probes, calibration):
    samples = {name: [] for name in layers}
    bounds = {}

    def capture(name, layer):
        def hook(_, args, output):
            x = args[0]
            samples[name].append(x.reshape(-1, x.shape[-1]))
            if name in probes:
                bounds[name] = max(bounds.get(name, 0), output.abs().max().item())
        return layer.register_forward_hook(hook)

    handles = [capture(name, layer) for name, layer in layers.items()]
    try:
        _forward(model, calibration)
    finally:
        for handle in handles:
            handle.remove()
    return {k: v[0] if len(v) == 1 else torch.cat(v) for k, v in samples.items()}, bounds


def _paired(pair, benchmark):
    if isinstance(pair, dict):
        return compare_sources(**pair)
    adapter = get_benchmark(benchmark)
    return compare_mappings(*({(s, t, i): ok for s, t, i, ok in adapter.episodes(run)} for run in pair))


@torch.inference_mode()
def run_diagnosis(model, inputs, groups, calibration, *, methods, probes=None, drift_inputs=None,
                  kernel="triton", options=None, layer_kwargs=None, measure=None,
                  latency_cells=None, paired=None, benchmark="libero"):
    """Map group names to Linear paths. Each method is built twice, never per subset.

    Optional paired[method] takes compare_sources kwargs or two native episode streams.
    latency_cells[method] holds four measured scores. measure receives all real models.
    """
    layers = {p: model.get_submodule(p) for paths in groups.values() for p in paths}
    samples, bounds = _calibrate(model, layers, layers if probes is None else probes, calibration)
    models = {"fp16": model}
    rows = {}
    report = {"methods": rows, "fp_bytes": sum(w.weight.nbytes for w in layers.values())}
    for name in methods:
        spec = QuantSpec(name, kernel=kernel, options=(options or {}).get(name, {}))
        build = get_method(name).build
        kwargs = (layer_kwargs or {}).get(name, {})

        def build_layers(config):
            return {p: build(layer, config, samples[p], **kwargs.get(p, {})) for p, layer in layers.items()}

        real = build_layers(spec)
        fake = _assemble(model, build_layers(replace(spec, simulated=True)))
        models[name] = _assemble(model, real)

        def replay(active):
            return _assemble(model, {p: real[p] for g in active for p in groups[g]})

        rows[name] = {
            "bytes": sum(t.nbytes for m in real.values() for k, t in m.state_dict().items() if k != "bias"),
            "conformance": kernel_conformance(model, fake, models[name], inputs),
            "factorial": module_factorial_replay(replay, groups, inputs),
            "drift": {},
            "latency": None, "compare": None,
        }

    views = {"calibration": calibration, "heldout": inputs, **(drift_inputs or {})}
    report["fp_drift"] = {}
    for name, m in models.items():
        for label, x in views.items():
            with CalibDriftProbe(m, bounds) as probe:
                _forward(m, x)
            dest = report["fp_drift"] if name == "fp16" else rows[name]["drift"]
            dest[label] = probe.sorted_summary()
    if measure:
        timing = report["timing"] = measure(models, inputs)
        for name, row in rows.items():
            row["schedule"] = plan_latency_matrix(timing["fp16"]["p50"], timing[name]["p50"])
    for name, row in rows.items():
        if latency_cells and name in latency_cells:
            row["latency"] = summarize_latency_matrix(latency_cells[name])
        if paired and name in paired:
            row["compare"] = _paired(paired[name], benchmark)
    return report


def render_json(report):
    return json.dumps(report, ensure_ascii=False, indent=2)


def render_markdown(report):
    lines = ["# EmbodiQ diagnosis", "", "| method | MAE | max abs | rel L2 | cosine | fake/FP L2 | real/fake L2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in report["methods"].items():
        c = row["conformance"]
        r = c["real"]
        lines.append(f"| {name} | {r['mae']:.7g} | {r['max_abs_err']:.7g} | {r['rel_l2']:.6%} | "
                     f"{r['cos_sim']:.8f} | {c['fake']['rel_l2']:.6%} | {c['real_vs_fake']['rel_l2']:.6%} |")
    for name, row in report["methods"].items():
        f = row["factorial"]
        lines += ["", f"## {name}", "", f"Selected weights {row['bytes']:,} bytes "
                  f"({report['fp_bytes'] / row['bytes']:.2f}× compression)", "", "### Factorial MAE", ""]
        for field in ("errors", "main_effects", "interactions"):
            lines.append(f"- {field} " + ", ".join(f"{k}={v:.7g}" for k, v in f[field].items()))
        lines += ["- non_monotonic " + (", ".join(f["non_monotonic"]) or "none"),
                  "", "### Calibration drift", "", "| input | layer | clip_rate | max_ratio | p99_ratio |",
                  "|---|---|---:|---:|---:|"]
        for label, layers in row["drift"].items():
            for path, d in layers.items():
                lines.append(f"| {label} | {path} | {d['clip_rate']:.6%} | {d['max_ratio']:.5f} | {d['p99_ratio']:.5f} |")
        lines.extend(["", "### Latency matrix", ""])
        if "schedule" in row:
            for k, cell in row["schedule"].items():
                lines.append(f"- {k} {cell['delay_ms']:.3f} ms ({cell['steps']} steps)")
        if row["latency"]:
            scores = row["latency"]
            for k in ("numeric_effect", "timing_effect", "net_effect", "interaction"):
                lines.append(f"- {k} = {scores[k]:.7g}")
            lines.append(f"- ranking_reversal = {scores['ranking_reversal']}")
        else:
            lines.append("Closed-loop scores pending.")
        lines.extend(["", "### Paired episodes", "", paired_table(row["compare"]) if row["compare"] else "Pending."])
    return "\n".join(lines)
