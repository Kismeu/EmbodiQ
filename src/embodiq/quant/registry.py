"""Layer builders shared by direct probes and policy quantization.

Register a builder with @register_method("name", w_bit=4). It receives
(linear, spec, inputs) and returns a module with dequantized() for swap checks.
Imports stay local so planning a QuantSpec never needs torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class QuantMethod:
    build: Callable
    w_bit: int
    artifact: bool
    format: str


METHODS: dict[str, QuantMethod] = {}


def register_method(name, *, w_bit=4, artifact=False, format=None):
    def register(build):
        METHODS[name] = QuantMethod(build, w_bit, artifact, format or f"int{w_bit}")
        return build
    return register


def get_method(name):
    if name not in METHODS:
        raise ValueError(f"unknown quantization method {name!r}")
    return METHODS[name]


@register_method("rtn")
@register_method("awq", artifact=True)
@register_method("hsa", artifact=True)
def _w4(linear, spec, inputs, *, input_scale=None, qparams=None, **artifact):
    from embodiq.quant.qlinear import QuantLinear, SimQuantLinear

    if spec.simulated:
        return SimQuantLinear(linear, spec.group_size, input_scale, qparams=qparams)
    kernel = "triton" if spec.kernel == "triton" else "tinygemm"
    return QuantLinear.from_linear(linear, spec.group_size, input_scale=input_scale,
                                   kernel=kernel, qparams=qparams, **artifact)


@register_method("gptq")
def _gptq(linear, spec, inputs):
    if inputs is None:
        return _w4(linear, spec, None)
    from embodiq.quant.gptq import gptq_quantize

    params = gptq_quantize(linear.weight, inputs, spec.group_size, **spec.options)
    return _w4(linear, spec, inputs, qparams=params)


@register_method("smoothquant", w_bit=8)
def _smoothquant(linear, spec, inputs):
    if inputs is None:
        from embodiq.quant.qlinear import Int8Linear
        return Int8Linear(linear, fast=spec.kernel == "triton")
    from embodiq.quant.smoothquant import SmoothQuantLinear

    return SmoothQuantLinear(linear, inputs, simulated=spec.simulated, **spec.options)


@register_method("fp8", w_bit=8, format="fp8")
def _fp8(linear, spec, inputs):
    from embodiq.quant.fp8 import FP8Linear

    return FP8Linear(linear, inputs, simulated=spec.simulated, **spec.options)
