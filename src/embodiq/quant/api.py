"""Policy quantization on loaded roots, sharing the same scope plan and swap checks.

Pass calibration={layer_name: tensor} for activation-calibrated protocols. The values
can also be ActivationCollector.export() records. AWQ and HSA still require
their own bound artifact before any layer is replaced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

from embodiq.quant.catalog import ACTIVATION_METHODS
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantReport, QuantSpec
from embodiq.quant.swap import apply_report, assert_no_linear_left_in_scope
from embodiq.quant.walker import DEFAULT_SCOPES, plan_quantization


def make_quant_apply(
    spec: QuantSpec,
    *,
    scopes: Optional[Iterable[str]] = None,
    artifact: Optional[str | Path] = None,
    calibration: Mapping | None = None,
    extra_skip: tuple[str, ...] = (),
    verbose: bool = True,
) -> Callable[[Mapping[str, object], str], QuantReport]:
    """Build the quantize-on-load callable for one run.

    Args:
        spec: method, bit width, group size, and (for HSA) the residual budget.
        scopes: the module range. Defaults to this family's DEFAULT_SCOPES.
        artifact: required for ``awq``/``hsa``; rejected for ``rtn``.
    """
    method = get_method(spec.method)
    if method.artifact and artifact is None:
        raise ValueError(
            f"method {spec.method!r} requires a quantization artifact produced by "
            f"its own calibration and scale/residual search. Pass "
            f"--quant-artifact. Running without one would execute RTN under an "
            f"{spec.method.upper()} label."
        )
    if not method.artifact and artifact is not None:
        raise ValueError(
            f"method {spec.method!r} takes no artifact; {artifact} would be ignored"
        )

    def apply(roots: Mapping[str, object], family: str) -> QuantReport:
        from embodiq.quant.artifact import QuantArtifact

        before_bytes = tensor_storage_bytes(roots)
        chosen = set(scopes) if scopes is not None else set(DEFAULT_SCOPES[family])
        report = plan_quantization(roots, family, spec, enabled_scopes=chosen,
                                   extra_skip=extra_skip)
        if not any(r.decision != "bf16" for r in report.layers):
            raise ValueError(f"No layers selected for {family}: {sorted(chosen)}")

        if spec.method in ACTIVATION_METHODS:
            # A wrong checkpoint's calibration must never silently reduce a
            # calibrated run to weight-only rounding or a no-input fallback.
            candidates = [r for r in report.layers if r.decision == method.format]
            if not calibration or not any(r.name in calibration for r in candidates):
                raise ValueError(f"{spec.method} requires calibration inputs for the selected layers")
            for rec in candidates:
                if rec.name not in calibration:
                    continue  # The collector can omit layers never reached during inference.
                data = calibration[rec.name]
                samples = data.get("samples") if isinstance(data, dict) else data
                if not getattr(samples, "ndim", 0) or not samples.numel() or samples.shape[-1] != rec.in_features:
                    raise ValueError(f"invalid calibration inputs for {rec.name}")

        bound = None
        if artifact is not None:
            # Loads, then validates the entire artifact against the loaded
            # weights BEFORE anything is replaced. A rejected artifact leaves the
            # model untouched rather than half-converted.
            loaded = QuantArtifact.load(artifact)
            bound = loaded.bind(roots, report, spec, family, scopes=chosen)
            if verbose:
                m = bound.meta
                print(f"  artifact {m['implementation']} v{m['implementation_version']} "
                      f"({m['artifact_sha256'][:8]}): {m['n_layers']} layers, "
                      f"{m['n_layers_with_input_scale']} input scales, "
                      f"{m['n_layers_with_clip']} clipped, "
                      f"{m['n_layers_with_residual']} with residual; "
                      f"method overhead {m['method_overhead_bytes'] / 2**20:,.1f} MiB")

        result = apply_report(
            roots, report, spec, verify=True, calibration=calibration,
            input_scales=bound.input_scales if bound else None,
            clips=bound.clips if bound else None,
            residuals=bound.residuals if bound else None,
        )
        assert_no_linear_left_in_scope(roots, report)
        report.swap = result  # type: ignore[attr-defined]
        report.tensor_storage_before = before_bytes
        report.tensor_storage_after = tensor_storage_bytes(roots)
        # Travels into the result JSON so an AWQ/HSA row names the implementation,
        # its version, its calibration set and its source checkpoint.
        report.artifact = bound.meta if bound else None  # type: ignore[attr-defined]
        if verbose:
            print(report.render())
            print(f"  swapped {result.n_replaced} modules; "
                  f"param fingerprint {result.fingerprint_before[:8]} -> "
                  f"{result.fingerprint_after[:8]}")
        return report

    return apply


def tensor_storage_bytes(roots):
    seen = set()
    total = 0
    for root in roots.values():
        for tensor in list(root.parameters()) + list(root.buffers()):
            storage = tensor.untyped_storage()
            key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
    return total


def fp16_apply(roots: Mapping[str, object], family: str) -> QuantReport:
    """No-op baseline that still produces a report, so FP16 rows carry the same
    layer accounting as quantized ones."""
    spec = QuantSpec(method="rtn", w_bit=16)
    return plan_quantization(roots, family, spec, enabled_scopes=set())
