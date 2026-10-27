"""AWQ reference port: grouping for VLA-Adapter, shared group scales, clip rule."""
import torch

from embodiq.quant.awq_official import (CallCapture, Group, JointLinears, clip_allowed, fastwam_groups, inspect_module,
                                        openvla_groups, search_group_scale, vla_adapter_groups)


def _names():
    names = []
    for i in range(2):
        p = f"model.language_model.model.layers.{i}"
        names += [f"{p}.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj")]
        names += [f"{p}.mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")]
        d = f"model.vision_backbone.featurizer.blocks.{i}"
        names += [f"{d}.attn.qkv", f"{d}.attn.proj", f"{d}.mlp.fc1", f"{d}.mlp.fc2"]
        s = f"model.vision_backbone.fused_featurizer.blocks.{i}"
        names += [f"{s}.attn.qkv", f"{s}.attn.proj", f"{s}.mlp.fc1"]  # SigLIP fc2 is int8
        a = f"action_head.model.mlp_resnet_blocks.{i}"
        names += [f"{a}.{x}" for x in ("q_proj", "k_self", "v_self", "k_adapter", "v_adapter", "k_task",
                                       "v_task", "o_proj", "ffn.1")]
    names += ["model.projector.fc1", "model.projector.fc2", "model.projector.fc3",
              "model.vision_backbone.fused_featurizer.attn_pool.q"]
    return names


def test_groups_follow_shared_inputs():
    groups, unscaled = vla_adapter_groups(_names())
    by = {(g.inspect, g.linears) for g in groups}
    L = "model.language_model.model.layers.0"
    A = "action_head.model.mlp_resnet_blocks.1"
    assert (f"{L}.self_attn", (f"{L}.self_attn.q_proj", f"{L}.self_attn.k_proj", f"{L}.self_attn.v_proj")) in by
    assert (f"{L}.mlp", (f"{L}.mlp.gate_proj", f"{L}.mlp.up_proj")) in by
    assert (f"{L}.mlp.down_proj", (f"{L}.mlp.down_proj",)) in by
    assert (A, (f"{A}.k_adapter", f"{A}.v_adapter")) in by and (f"{A}.ffn", (f"{A}.ffn.1",)) in by
    # GQA o_proj and the never-executed attn_pool are the only layers without a group
    assert unscaled == sorted(["model.language_model.model.layers.0.self_attn.o_proj",
                               "model.language_model.model.layers.1.self_attn.o_proj",
                               "model.vision_backbone.fused_featurizer.attn_pool.q"])
    assert sum(len(g.linears) for g in groups) + len(unscaled) == len(_names())


def test_clip_rule_matches_the_reference():
    # (SigLIP attn_pool.q is a query projection the name rule misses; it never executes, so it
    # has no activations and the generator never clips it.)
    for name in ("x.self_attn.q_proj", "x.self_attn.k_proj", "x.attn.qkv", "x.k_self", "x.k_adapter",
                 "x.k_task"):
        assert not clip_allowed(name), name
    for name in ("x.self_attn.v_proj", "x.self_attn.o_proj", "x.mlp.down_proj", "x.v_self", "x.ffn.1",
                 "x.attn.proj", "x.mlp.fc2"):
        assert clip_allowed(name), name


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = torch.nn.Linear(256, 64), torch.nn.Linear(256, 64)

    def forward(self, x):
        return self.a(x) * torch.sigmoid(self.b(x))


def test_group_shares_one_scale_and_is_never_worse_than_rtn():
    torch.manual_seed(0)
    block = _Block().eval()
    calls = []
    for _ in range(8):
        x = torch.randn(32, 256)
        x[:, :8] *= 30  # a few salient channels, as AWQ assumes
        calls.append(((x,), {}))
    mean_abs = torch.cat([c[0][0] for c in calls]).abs().mean(0)
    before = [block.a.weight.clone(), block.b.weight.clone()]
    best = search_group_scale(block, [block.a, block.b], calls, mean_abs)
    assert best["loss"] <= best["rtn_loss"] and best["n_calls"] == 8
    assert best["ratio"] > 0  # salient channels make a non-trivial scale pay off
    assert torch.equal(block.a.weight, before[0]) and torch.equal(block.b.weight, before[1])  # restored


def test_silent_channels_are_not_shrunk_below_the_floor():
    # sparse input: half the channels never fire in calibration; without the floor they get
    # s ~ 1e-4 ** a and their error is amplified by 1/s once they fire on a new frame
    torch.manual_seed(0)
    block = _Block().eval()
    calls = []
    for _ in range(8):
        x = torch.randn(32, 256).relu()
        x[:, 128:] = 0
        x[:, :8] *= 30
        calls.append(((x,), {}))
    mean_abs = torch.cat([c[0][0] for c in calls]).abs().mean(0)
    best = search_group_scale(block, [block.a, block.b], calls, mean_abs)
    s = best["scale"]
    assert best["ratio"] > 0
    assert float(s.min() / s.max()) >= 0.01 ** best["ratio"] - 1e-6


def test_openvla_groups_follow_the_reference_llama_mapping():
    names = [f"language_model.model.layers.{i}.{m}" for i in range(32)
             for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    groups, unscaled = openvla_groups(names)
    L = "language_model.model.layers.3"
    by = {(g.inspect, g.linears) for g in groups}
    assert (f"{L}.self_attn.o_proj", (f"{L}.self_attn.o_proj",)) in by    # MHA: o is scaled (by v)
    assert (f"{L}.self_attn", (f"{L}.self_attn.q_proj", f"{L}.self_attn.k_proj", f"{L}.self_attn.v_proj")) in by
    assert unscaled == [] and len(groups) == 32 * 4 and sum(len(g.linears) for g in groups) == 224


def test_capture_can_be_switched_off_for_decode_calls():
    lin = torch.nn.Linear(4, 4)
    with CallCapture({"lin": lin}) as cap:
        lin(torch.randn(1, 5, 4))      # prefill: kept
        cap.enabled = False
        lin(torch.randn(1, 1, 4))      # one cached decode step: not replayed
        cap.enabled = True
    assert [a[0].shape[1] for a, _ in cap.calls["lin"]] == [5]


def test_fastwam_groups_and_clip_rule():
    leaves = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
              "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2")
    names = [f"{e}.blocks.{i}.{m}" for e in ("video_expert", "action_expert") for i in range(30) for m in leaves]
    groups, unscaled = fastwam_groups(names)
    B = "action_expert.blocks.7"
    by = {(g.inspect, g.linears, g.joint) for g in groups}
    assert (f"{B}.self_attn.q", (f"{B}.self_attn.q", f"{B}.self_attn.k", f"{B}.self_attn.v"), True) in by
    assert (f"{B}.cross_attn", (f"{B}.cross_attn.k", f"{B}.cross_attn.v"), False) in by
    assert (f"{B}.ffn", (f"{B}.ffn.0",), False) in by
    assert unscaled == [] and sum(len(g.linears) for g in groups) == 600
    # Wan's plainly named query/key projections are not clipped, like q_proj/k_proj
    assert not clip_allowed(f"{B}.self_attn.q") and not clip_allowed(f"{B}.cross_attn.k")
    assert clip_allowed(f"{B}.self_attn.v") and clip_allowed(f"{B}.ffn.0")


def test_joint_group_measures_its_own_outputs():
    torch.manual_seed(0)
    q, k = torch.nn.Linear(256, 32), torch.nn.Linear(256, 48)
    module = inspect_module(Group("q", ("q", "k"), joint=True), q, [q, k])
    x = torch.randn(4, 256)
    assert isinstance(module, JointLinears) and torch.equal(module(x), torch.cat([q(x), k(x)], -1))
    calls = []
    for _ in range(6):
        x = torch.randn(16, 256)
        x[:, :4] *= 25
        calls.append(((x,), {}))
    mean_abs = torch.cat([c[0][0] for c in calls]).abs().mean(0)
    best = search_group_scale(module, [q, k], calls, mean_abs)
    assert best["loss"] <= best["rtn_loss"] and best["ratio"] > 0
    assert inspect_module(Group("m", ("a",)), q, [q]) is q
