"""msgpack with numpy arrays, in the encoding openpi's policy server and client use.

An array travels as ``{b"__ndarray__": True, b"data": bytes, b"dtype": str, b"shape": list}``
and a numpy scalar as ``{b"__npgeneric__": True, b"data": value, b"dtype": str}``. Object,
void and complex arrays are refused: nothing that would need pickle crosses the wire.
"""
from __future__ import annotations

import msgpack
import numpy as np


def _default(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"unsupported dtype on the wire: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _hook(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj) -> bytes:
    return msgpack.packb(obj, default=_default)


def unpackb(data: bytes):
    return msgpack.unpackb(data, object_hook=_hook)
