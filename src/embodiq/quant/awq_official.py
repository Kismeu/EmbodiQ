"""AWQ as in the reference implementation (mit-han-lab/llm-awq, MIT), ported to VLA-Adapter.

Follows awq/quantize/auto_scale.py and auto_clip.py:

* **Groups of linears that share an input get ONE scale**, searched on the output of
  an inspected module (``module2inspect``), not on each linear alone.
* Candidates ``s = mean|x| ** a`` for ``a = i / 20``, ``i = 0..19``, normalized by
  ``sqrt(max(s) * min(s))``; the weights are fake-quantized as ``Q(W * s) / s`` and
  the loss is the MSE of the inspected module's output over ALL captured calls
  (official: 128 samples). ``a = 0`` is plain RTN, so a group is never worse than
  RTN on the calibration data.
* A group with no shared predecessor to fold into (Qwen2 ``o_proj`` under GQA,
  where v and o shapes differ) is not scaled, as in the reference.
* Clipping: every int4 layer except query/key projections (reference condition:
  name contains ``q_``, ``k_``, ``query``, ``key`` or ``Wqkv``; a fused ViT
  ``attn.qkv`` holds q and k, so it is skipped too), per (output channel, group),
  ``max_shrink`` 0.5 over a 20-point grid, on the scaled weights with inputs divided
  by the scale, using >= 512 sampled input tokens.

Deviation 1 (found on VLA-Adapter): ``mean|x|`` is floored at ``FLOOR`` (1%) of its
maximum before the grid. The action head's input is sparse: 40-60% of its channels are
exactly zero on a given frame, and which ones fire changes from frame to frame. The
reference formula gives a channel that was (nearly) silent in calibration a scale near
``1e-4 ** a``; at run time its input is multiplied by ``1/s`` (about 100x), so when it
fires on a new frame its quantization error is amplified by the same factor. Searched on
128 calibration frames and scored on 50 held-out frames, the reference scales were up to
132x worse than RTN on the block output (8x on average); with the floor every block is
at most RTN (0.87x on average). Floors of 1%, 5% or the mean gave the same result; 1% is
the smallest change. Channels above the floor are scaled exactly as in the reference.

Deviation 2: the reference folds ``1/s`` into the predecessor
(LayerNorm, previous linear, or a ScaledActivation). Here every linear in a group
carries the same ``input_scale`` and QuantLinear multiplies its input by ``1/s`` at
run time. For a shared ``s`` that is the same function up to bf16 rounding; it costs
one elementwise multiply per linear and keeps the artifact format unchanged.

OpenVLA (LLaMA-2 7B language model, ``llm`` scope only) uses the reference's LLaMA
groups as they are: q/k/v (self_attn), o_proj scaled by v_proj (multi-head attention:
v and o have the same shape, unlike Qwen2's GQA), gate/up (mlp), down_proj.
OpenVLA decodes its 7 action tokens one at a time; calibration replays only the
prefill call of each step (``CallCapture.enabled`` is switched off for cached
single-token decode calls), as the reference calibrates on whole sequences.

FastWAM (Wan2.2 mixture of transformers, video and action experts, ``video_dit`` and
``action_dit`` scopes): the experts' self-attention is computed jointly over both
experts' tokens (fastwam mot.MoT), so no ``self_attn`` module can be replayed alone.
Deviation 3: for q/k/v the loss is the MSE of their concatenated outputs
(``Group.joint``) instead of the attention output. Cross-attention (its q on the
tokens; k/v on the text context) and the FFN are called as whole modules and use
the reference loss; o and ffn.2 are inspected on their own output.

Groups for VLA-Adapter (one ``Group`` per shared input):

=====================  ==============================  ==========================
component              linears sharing one scale        inspected module
=====================  ==============================  ==========================
LLM (Qwen2) layer      q_proj, k_proj, v_proj           self_attn
                       gate_proj, up_proj               mlp
                       down_proj                        down_proj
                       o_proj                           -- not scaled (GQA)
ViT block (DINOv2,     attn.qkv                         attn
SigLIP)                attn.proj (after v)              attn.proj
                       mlp.fc1                          mlp
                       mlp.fc2 (after GELU; DINO only;  mlp.fc2
                       SigLIP fc2 is int8)
projector              fc1 / fc2 / fc3                  each linear
action-head block      q_proj, k_self, v_self (x)       whole block
                       k_adapter, v_adapter             whole block
                       k_task, v_task                   whole block
                       o_proj                           o_proj
                       ffn.1 (after LayerNorm)          ffn
=====================  ==============================  ==========================
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from embodiq.quant.awq_blocks import first_output, map_tensors, search_clip
from embodiq.quant.pack import dequantize_int4, group_quantize_int4

IMPLEMENTATION = "awq_reference_port_v2"
N_GRID = 20
FLOOR = 0.01  # of max mean|x|; see deviation 1
CLIP_SKIP = ("q_", "k_", "query", "key", "Wqkv", "qkv")
CLIP_SKIP_LEAVES = ("q", "k")  # Wan DiT names its query/key projections plainly


@dataclass(frozen=True)
class Group:
    inspect: str               # module whose output measures the loss (its calls are replayed)
    linears: tuple[str, ...]   # full layer names sharing one input scale
    joint: bool = False        # inspect = the first linear's input; loss on the linears' own outputs


def clip_allowed(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return leaf not in CLIP_SKIP_LEAVES and not any(token in leaf for token in CLIP_SKIP)


def vla_adapter_groups(layer_names) -> tuple[list[Group], list[str]]:
    """Groups for the int4 layers present; returns (groups, int4 layers left unscaled)."""
    add, blocks, done = _group_builder(layer_names)
    _llm_groups(add, blocks, scale_o=False)  # Qwen2 GQA: v (896->128) cannot carry o_proj's scale
    for vit in ("model.vision_backbone.featurizer.blocks.", "model.vision_backbone.fused_featurizer.blocks."):
        for p in blocks(vit):
            add(f"{p}.attn", f"{p}.attn.qkv")
            add(f"{p}.attn.proj", f"{p}.attn.proj")
            add(f"{p}.mlp", f"{p}.mlp.fc1")
            add(f"{p}.mlp.fc2", f"{p}.mlp.fc2")
    for fc in ("fc1", "fc2", "fc3"):
        add(f"model.projector.{fc}", f"model.projector.{fc}")
    for p in blocks("action_head.model.mlp_resnet_blocks."):
        add(p, f"{p}.q_proj", f"{p}.k_self", f"{p}.v_self")
        add(p, f"{p}.k_adapter", f"{p}.v_adapter")
        add(p, f"{p}.k_task", f"{p}.v_task")
        add(f"{p}.o_proj", f"{p}.o_proj")
        add(f"{p}.ffn", f"{p}.ffn.1")
    return done()


def _llm_groups(add, blocks, *, scale_o, prefix="model.language_model.model.layers."):
    for p in blocks(prefix):
        add(f"{p}.self_attn", f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj")
        if scale_o:
            add(f"{p}.self_attn.o_proj", f"{p}.self_attn.o_proj")
        add(f"{p}.mlp", f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj")
        add(f"{p}.mlp.down_proj", f"{p}.mlp.down_proj")


def _group_builder(layer_names):
    names = set(layer_names)
    groups: list[Group] = []

    def add(inspect, *linears, joint=False):
        present = tuple(n for n in linears if n in names)
        if present:
            groups.append(Group(inspect, present, joint))

    def blocks(prefix):
        ids = sorted({int(n[len(prefix):].split(".", 1)[0]) for n in names if n.startswith(prefix)})
        return [f"{prefix}{i}" for i in ids]

    def done():
        covered = {n for g in groups for n in g.linears}
        return groups, sorted(names - covered)
    return add, blocks, done


def openvla_groups(layer_names) -> tuple[list[Group], list[str]]:
    """Groups for OpenVLA's int4 layers (LLaMA); returns (groups, int4 layers left unscaled)."""
    add, blocks, done = _group_builder(layer_names)
    # one quantization root: layer names carry no root prefix (walker.plan_quantization)
    _llm_groups(add, blocks, scale_o=True, prefix="language_model.model.layers.")
    return done()


def fastwam_groups(layer_names) -> tuple[list[Group], list[str]]:
    """Groups for FastWAM's int4 layers; returns (groups, int4 layers left unscaled)."""
    add, blocks, done = _group_builder(layer_names)
    for expert in ("video_expert.blocks.", "action_expert.blocks."):
        for p in blocks(expert):
            # self-attention is joint across experts: loss on q/k/v's own outputs (deviation 3)
            add(f"{p}.self_attn.q", f"{p}.self_attn.q", f"{p}.self_attn.k", f"{p}.self_attn.v", joint=True)
            add(f"{p}.self_attn.o", f"{p}.self_attn.o")
            add(f"{p}.cross_attn", f"{p}.cross_attn.q")
            add(f"{p}.cross_attn", f"{p}.cross_attn.k", f"{p}.cross_attn.v")
            add(f"{p}.cross_attn.o", f"{p}.cross_attn.o")
            add(f"{p}.ffn", f"{p}.ffn.0")
            add(f"{p}.ffn.2", f"{p}.ffn.2")
    return done()


class JointLinears(torch.nn.Module):
    """Linears sharing one input, as one module whose output is theirs concatenated."""

    def __init__(self, linears):
        super().__init__()
        self.linears = torch.nn.ModuleList(linears)

    def forward(self, x, *args, **kwargs):
        return torch.cat([layer(x) for layer in self.linears], dim=-1)


def inspect_module(group, module, linears):
    """What a group's loss is measured on: the captured module, or its own linears (``joint``)."""
    return JointLinears(linears) if group.joint else module


def resolve(roots, full_name):
    """The module a layer name refers to; names carry the root's name only when there are several roots."""
    if len(roots) == 1:
        (only,) = roots.values()
        return only.get_submodule(full_name)
    root, _, local = full_name.partition(".")
    return roots[root].get_submodule(local) if local else roots[root]


class CallCapture:
    """Every call's (args, kwargs) to the given modules, on CPU (cache-free replay)."""

    def __init__(self, modules: dict):
        self.modules, self.calls, self.handles = modules, {n: [] for n in modules}, []
        self.enabled = True  # switched off by the caller for calls that must not be replayed

    def __enter__(self):
        for name, module in self.modules.items():
            def hook(mod, args, kwargs, name=name):
                if not self.enabled:
                    return
                kw = dict(kwargs)
                if kw.get("past_key_value") is not None:
                    cache = kw["past_key_value"]
                    if not hasattr(cache, "get_seq_length") or cache.get_seq_length(getattr(mod, "layer_idx", 0)) != 0:
                        raise ValueError("AWQ calibration needs cache-free calls")
                    kw["past_key_value"], kw["use_cache"] = None, False
                self.calls[name].append((map_tensors(args, "cpu"), map_tensors(kw, "cpu")))
            self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
        return self

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()


def fake_quant(weight, scale, group_size):
    q, sc, z = group_quantize_int4(weight.float() * scale[None], group_size)
    # the runtime packs group scales/zeros in bf16
    return dequantize_int4(q, sc.bfloat16(), z.bfloat16(), group_size) / scale[None]


@torch.no_grad()
def search_group_scale(inspect, linears, calls, mean_abs, *, group_size=128, n_grid=N_GRID, floor=FLOOR):
    """One shared scale for ``linears``, chosen on the inspected module's output over all calls."""
    if not calls:
        raise ValueError("no calibration calls for the inspected module")
    device = linears[0].weight.device
    gpu_calls = [(map_tensors(a, device), map_tensors(k, device)) for a, k in calls]
    reference = [first_output(inspect(*a, **k)).float() for a, k in gpu_calls]
    backups = [layer.weight.detach().clone() for layer in linears]
    x_max = mean_abs.to(device).float()
    x_max = x_max.clamp(min=floor * float(x_max.max()))
    history, best = [], None
    try:
        for i in range(n_grid):
            s = x_max.pow(i / n_grid).clamp(min=1e-4)
            s = s / (s.max() * s.min()).sqrt()
            for layer, w in zip(linears, backups):
                layer.weight.copy_(fake_quant(w, s, group_size).to(layer.weight.dtype))
            sq, count = 0.0, 0
            for (a, k), ref in zip(gpu_calls, reference):
                out = first_output(inspect(*a, **k)).float()
                sq += float((out - ref).square().sum())
                count += out.numel()
            loss = sq / count
            if loss != loss:
                raise ValueError("non-finite AWQ loss")
            history.append(loss)
            if best is None or loss < best["loss"]:
                best = dict(scale=s.cpu().clone(), ratio=i / n_grid, loss=loss)
    finally:
        for layer, w in zip(linears, backups):
            layer.weight.copy_(w)
        del gpu_calls, reference
    best.update(rtn_loss=history[0], losses=history, n_calls=len(calls))
    return best


def clip_for(layer, samples, scale, group_size=128):
    return search_clip(layer.weight, samples, scale, group_size=group_size)["clip_max"]


GROUPS = {"vla_adapter": vla_adapter_groups, "openvla": openvla_groups, "fastwam": fastwam_groups}
