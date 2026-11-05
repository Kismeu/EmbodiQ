"""CUDA graphs for fixed-shape model blocks: record once per input signature, then replay.

Most of a VLA-Adapter action is CPU time spent launching ~1,000 small kernels (an
idle L40 does the GPU work of an action in 26 ms; the action takes 100-135 ms). A CUDA
graph records those launches once and replays them in one call.

``graph(fn)`` returns a callable with the same signature. Per input signature (shapes,
dtypes and devices of tensor arguments; identity of module arguments; values of plain
ones) it runs ``fn`` normally ``WARMUP`` times, then records it into a graph, and from
then on copies the inputs into the recorded buffers and replays. Results are therefore
the same kernels on the same data as eager execution.

Contract: outputs are the recorded buffers. They stay valid until the next call of the
same graphed callable with the same signature, which overwrites them.

A block that cannot be recorded (it synchronizes with the host, or allocates by
data-dependent size) raises ``GraphCaptureError``: a failed capture can leave the CUDA
allocator and RNG in a state where later graphs misbehave (seen with HF Qwen2's
attention-mask check), so only blocks known to be capturable may be graphed, and the
process should end after this error rather than carry on.
"""
from __future__ import annotations

import torch

WARMUP = 2


class GraphCaptureError(RuntimeError):
    pass


def _signature(value):
    if isinstance(value, torch.Tensor):
        return ("T", tuple(value.shape), value.dtype, value.device, value.requires_grad)
    if isinstance(value, torch.nn.Module):
        return ("M", id(value))
    if value is None or isinstance(value, (bool, int, float, str)):
        return ("V", value)
    if isinstance(value, (tuple, list)):
        return ("L", type(value).__name__, tuple(_signature(v) for v in value))
    raise TypeError(type(value).__name__)


def _tensors(value, out):
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, (tuple, list)):
        for v in value:
            _tensors(v, out)
    return out


def _rebuild(value, it):
    if isinstance(value, torch.Tensor):
        return next(it)
    if isinstance(value, (tuple, list)):
        return type(value)(_rebuild(v, it) for v in value)
    return value


class Graphed:
    def __init__(self, fn, name: str, pool=None):
        self.fn, self.name = fn, name
        self.pool = pool if pool is not None else torch.cuda.graph_pool_handle()
        self.entries, self.seen = {}, {}
        self.replays = 0

    def __call__(self, *args, **kwargs):
        try:
            key = (_signature(list(args)), tuple(sorted((k, _signature(v)) for k, v in kwargs.items())))
        except TypeError as exc:  # an argument kind the cache cannot key on: never silently eager
            raise GraphCaptureError(f"cuda graph: {self.name} got an unsupported argument ({exc})") from None
        if torch.is_grad_enabled():
            return self.fn(*args, **kwargs)
        entry = self.entries.get(key)
        if entry is None:
            self.seen[key] = self.seen.get(key, 0) + 1
            if self.seen[key] <= WARMUP:
                return self.fn(*args, **kwargs)
            entry = self._record(key, args, kwargs)
        graph, static_in, out = entry
        for dst, src in zip(static_in, _tensors([list(args), [kwargs[k] for k in sorted(kwargs)]], [])):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        graph.replay()
        self.replays += 1
        return out

    def _record(self, key, args, kwargs):
        names = sorted(kwargs)
        flat = _tensors([list(args), [kwargs[k] for k in names]], [])
        static = [t.clone() for t in flat]
        it = iter(static)
        s_args = _rebuild(list(args), it)
        s_kwargs = dict(zip(names, _rebuild([kwargs[k] for k in names], it)))
        graph = torch.cuda.CUDAGraph()
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.fn(*s_args, **s_kwargs)   # warm-up on the side stream, as capture requires
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph, pool=self.pool):
                out = self.fn(*s_args, **s_kwargs)
        except Exception as exc:  # e.g. a host synchronization inside the block
            raise GraphCaptureError(f"cuda graph: {self.name} cannot be recorded "
                                    f"({type(exc).__name__}: {str(exc)[:200]})") from exc
        entry = (graph, static, out)
        self.entries[key] = entry
        return entry


def graph_method(obj, attr: str, name: str, pool=None) -> Graphed:
    """Replace ``obj.attr`` (a bound method, e.g. a module's forward) by its graphed version."""
    g = Graphed(getattr(obj, attr), name, pool)
    setattr(obj, attr, g)
    return g
