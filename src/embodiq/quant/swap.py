"""Replace nn.Linear leaves with quantized modules, and PROVE the swap worked.

The failure this defends against: FastWAM calls ``load_state_dict(strict=False)``
in six places. Swapping a Linear renames ``weight`` to ``packed``/``scales_zeros``,
so a checkpoint load AFTER the swap silently drops every quantized tensor and
leaves random init. The model still runs. It looks exactly like "INT4 destroyed
FastWAM".

Two defenses, both cheap:
  * an ordering rule -- load the checkpoint FIRST, quantize SECOND, asserted here;
  * a post-swap check that every replaced module reconstructs its original weight
    to within the expected quantization error band, and that nothing still looks
    like fresh init.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Mapping, Optional

import torch
import torch.nn as nn

from embodiq.quant.pack import dequantize_int4, group_quantize_int4
from embodiq.quant.qlinear import Int8Linear, QuantLinear, SimQuantLinear
from embodiq.quant.registry import get_method
from embodiq.quant.spec import LayerRecord, QuantReport, QuantSpec

# Expected relative Frobenius error of group-wise INT4 on real weight matrices.
# Uniform quantization of a roughly-Gaussian group of 128 at 4 bits lands near
# 0.10; anything far above means the swap or the layout is broken, anything at
# ~0 means nothing was actually quantized.
INT4_REL_ERR_BAND = (0.005, 0.35)
INT8_REL_ERR_BAND = (0.0001, 0.05)
# An HSA module restores a slice of its input channels exactly, so its
# reconstruction error sits BELOW the plain-RTN band by design. Keeping the
# upper bound catches a broken layout; the lower bound is relaxed because
# "almost no error" is the intended outcome here, not a sign of a no-op swap --
# the residual-bearing layers are separately asserted to be non-empty by
# quant.artifact._check_method_shape.
INT4_RESIDUAL_REL_ERR_BAND = (0.0, 0.35)
# AWQ-scaled or clipped layers: the packed kernel must reproduce the reference
# quantization Q(clamp(W*s))/s computed independently in float32 (bf16 tolerance),
# and that reference must differ from W (the layer really was quantized). A band on
# the unweighted weight error does not apply: AWQ minimizes activation-weighted
# output error and legitimately raises it (0.41-0.50 measured on DINO qkv).
EXACT_REL_TOL = 0.02
QUANTIZED_MIN_REL = 0.005


@dataclass
class SwapResult:
    replaced: dict[str, str] = field(default_factory=dict)   # name -> module class
    skipped: list[str] = field(default_factory=list)
    fingerprint_before: str = ""
    fingerprint_after: str = ""
    checks: list[dict] = field(default_factory=list)

    @property
    def n_replaced(self) -> int:
        return len(self.replaced)


def param_fingerprint(roots: Mapping[str, nn.Module]) -> str:
    """sha256 over (name, shape, mean|p|) for every parameter.

    Goes into the result JSON. An accidental re-init is then visible as a diff
    between two runs rather than as an unexplained accuracy cliff.
    """
    h = hashlib.sha256()
    for root_name in sorted(roots):
        for name, p in sorted(roots[root_name].named_parameters()):
            h.update(f"{root_name}.{name}".encode())
            h.update(str(tuple(p.shape)).encode())
            h.update(f"{float(p.detach().float().abs().mean()):.6e}".encode())
    return h.hexdigest()


def _get_parent(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p) if not p.isdigit() else obj[int(p)]
    return obj, parts[-1]


def _set_child(parent: nn.Module, attr: str, mod: nn.Module) -> None:
    if attr.isdigit():
        parent[int(attr)] = mod
    else:
        setattr(parent, attr, mod)


def apply_report(
    roots: Mapping[str, nn.Module],
    report: QuantReport,
    spec: QuantSpec,
    *,
    input_scales: Optional[Mapping[str, torch.Tensor]] = None,
    residuals: Optional[Mapping[str, tuple[torch.Tensor, torch.Tensor]]] = None,
    clips: Optional[Mapping[str, torch.Tensor]] = None,
    calibration: Mapping | None = None,
    verify: bool = True,
) -> SwapResult:
    """Swap in the modules the plan decided on. Checkpoint must ALREADY be loaded."""
    res = SwapResult(fingerprint_before=param_fingerprint(roots))
    input_scales = input_scales or {}
    residuals = residuals or {}
    clips = clips or {}
    calibration = calibration or {}
    method = get_method(spec.method)
    by_name = {r.name: r for r in report.layers}

    for name, rec in by_name.items():
        if rec.decision == "bf16":
            res.skipped.append(name)
            continue
        root_name, _, local = name.partition(".") if len(roots) > 1 else ("", "", name)
        root = roots[root_name] if root_name in roots else next(iter(roots.values()))
        local = local or name
        parent, attr = _get_parent(root, local)
        linear = getattr(parent, attr) if not attr.isdigit() else parent[int(attr)]
        if not isinstance(linear, nn.Linear):
            raise RuntimeError(f"{name} is {type(linear).__name__}, not nn.Linear -- "
                               f"was the model already quantized, or the report stale?")
        w_before = linear.weight.detach().float().clone()

        ridx, rval = residuals.get(name, (None, None))
        if rec.decision != method.format:  # unaligned W4 fallback
            new = Int8Linear(linear, fast=spec.kernel == "triton")
        else:
            data = calibration.get(name)
            inputs = data["samples"] if isinstance(data, dict) else data
            params = {}
            if method.artifact:
                params = dict(input_scale=input_scales.get(name), clip_max=clips.get(name),
                              residual_idx=ridx, residual_val=rval)
            local_spec = replace(spec, group_size=rec.group_size) if spec.group_size == "auto" else spec
            new = method.build(linear, local_spec, inputs, **params)
            # Pure PyTorch builders carry their own codebooks, rotations,
            # per-channel scales or mixed-bit buffers. Count the actual storage.
            if not isinstance(new, (QuantLinear, SimQuantLinear)):
                rec.kernel = type(new).__name__
                rec.bytes_q = sum(t.nbytes for k, t in new.named_buffers() if k != "bias")
            if ridx is not None and not spec.simulated:
                rec.residual_units = int(ridx.numel())
                rec.residual_bytes = int(rval.numel() * 2)
                rec.index_bytes = int(ridx.numel() * 4)

        band = INT4_REL_ERR_BAND if rec.decision == "int4" else INT8_REL_ERR_BAND
        if ridx is not None:
            band = INT4_RESIDUAL_REL_ERR_BAND
        _set_child(parent, attr, new)
        res.replaced[name] = type(new).__name__

        if verify:
            w_after = (new.weight.detach().float() if isinstance(new, SimQuantLinear)
                       else new.dequantized())
            scale, clip = input_scales.get(name), clips.get(name)
            exact = (isinstance(new, QuantLinear) and new.res_idx is None
                     and (scale is not None or clip is not None))
            rel_vs_original = float((w_after - w_before).norm() / w_before.norm().clamp(min=1e-12))
            check = {"name": name, "decision": rec.decision, "rel_fro_vs_original": rel_vs_original}
            if exact:
                reference = quantized_reference(w_before, scale, clip, rec.group_size)
                rel = float((w_after - reference).norm() / reference.norm().clamp(min=1e-12))
                moved = float((reference - w_before).norm() / w_before.norm().clamp(min=1e-12))
                ok = rel <= EXACT_REL_TOL and moved >= QUANTIZED_MIN_REL
                check.update(rel_fro=rel, band=(0.0, EXACT_REL_TOL), ok=ok, check="exact_reference")
                why = (f"packed weight differs from the reference quantization by {rel:.4f} "
                       f"(tolerance {EXACT_REL_TOL}): the layout or the scales are wrong"
                       if rel > EXACT_REL_TOL else
                       f"reference quantization moved the weight by only {moved:.4f}: not quantized")
            else:
                rel = rel_vs_original
                # SmoothQuant rounds W*s. Undoing s magnifies errors on near-silent inputs.
                smooth = getattr(new, "smooth_scale", None)
                if smooth is not None:
                    rel = float(((w_after - w_before) * smooth).norm() / (w_before * smooth).norm())
                ok = band[0] <= rel <= band[1]
                check.update(rel_fro=rel, band=band, ok=ok, check="scaled_band" if smooth is not None else "band")
                why = (f"reconstruction error {rel:.4f} outside {band}. Below the band means the weight "
                       f"was not actually quantized; above means the layout or the scales are wrong.")
            rec.calib_out_rel_err = rel
            res.checks.append(check)
            if not ok:
                raise RuntimeError(f"swap verification failed for {name}: {why}")

    res.fingerprint_after = param_fingerprint(roots)
    return res


def quantized_reference(weight, input_scale, clip_max, group_size):
    """What QuantLinear should hold, computed independently: Q(clamp(W*s)) mapped back by 1/s."""
    w = weight.float()
    s = input_scale.to(w.device).float().unsqueeze(0) if input_scale is not None else None
    w_eff = w * s if s is not None else w
    if clip_max is not None:
        bounds = clip_max.to(w.device).float().unsqueeze(-1)
        w_eff = w_eff.reshape(w.shape[0], -1, group_size).clamp(-bounds, bounds).reshape_as(w)
    q, scales, zeros = group_quantize_int4(w_eff, group_size)
    # the kernel holds group scales/zeros and s_inv in bf16; mirror that rounding so the
    # tolerance measures layout and scaling, not bf16 precision
    w_hat = dequantize_int4(q, scales.to(torch.bfloat16).float(), zeros.to(torch.bfloat16).float(), group_size)
    return w_hat * (1.0 / s.to(torch.bfloat16)).float() if s is not None else w_hat


def assert_no_linear_left_in_scope(roots: Mapping[str, nn.Module], report: QuantReport) -> None:
    """Every layer the report marked for quantization must actually be gone.

    A subset match is not good enough -- that is precisely how a partially
    applied swap hides.
    """
    want = {r.name for r in report.layers if r.decision != "bf16"}
    still: list[str] = []
    for root_name, root in roots.items():
        for name, mod in root.named_modules():
            full = f"{root_name}.{name}" if len(roots) > 1 else name
            if full in want and isinstance(mod, nn.Linear):
                still.append(full)
    if still:
        raise RuntimeError(f"{len(still)} layers were planned but not replaced: {still[:10]}")
