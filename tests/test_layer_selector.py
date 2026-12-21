from copy import deepcopy

import pytest
import torch
from torch import nn

from embodiq.quant import triton_w4
from embodiq.quant.layer_selector import LayerSelector, select_keep_layers
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantSpec


def test_one_backward_matches_dense_weight_gradients():
    torch.manual_seed(6)
    model = nn.Sequential(nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 3))
    x = torch.randn(6, 4)
    samples = []

    def quant(layer, tokens):
        samples.append(tokens)
        q = deepcopy(layer)
        q.weight.copy_(layer.weight.round(decimals=1))
        return q

    s = LayerSelector(model, quant, ["0", "2"], calibration=x)
    torch.testing.assert_close(samples[1], model[:2](x))
    calls = []
    s.gates.register_hook(lambda grad: calls.append(grad))
    scores = s.screen({"a": x[:2], "b": x[2:]}, top_m=1)
    assert len(calls) == 1 and s.top == [max(scores, key=scores.get)]
    loss = (s.full(x) - model(x).detach()).square().sum()
    weights = [q.weight for q in s.quant.values()]
    for p, grad in zip(s.layers, torch.autograd.grad(loss, weights)):
        exact = (grad * (s.layers[p].weight - s.quant[p].weight)).sum().abs()
        assert scores[p] == pytest.approx(exact.item(), abs=1e-7)
    assert all(p.grad is None for p in model.parameters())


class Sum(nn.ModuleDict):
    def forward(self, x):
        return sum(layer(x) for layer in self.values())


def test_bidirectional_conflict_and_cancellation():
    model = Sum({p: nn.Linear(1, 1, bias=False) for p in "abc"})
    for layer in model.values():
        nn.init.zeros_(layer.weight)
    offsets = iter([1., -.8, .1])

    def quant(layer, _):
        q = deepcopy(layer)
        q.weight.fill_(next(offsets))
        return q

    s = LayerSelector(model, quant, model.keys())
    s.screen({"global": torch.ones(2, 1), "wrist": torch.full((1, 1), 2.)})
    d = s.verify(top_k=3)
    v = d["scenes"]["global"]
    assert v["full_mae"] == pytest.approx(.3)
    assert v["isolated"]["a"] == pytest.approx(1.)
    assert v["restore_gain"]["a"] == pytest.approx(-.4)
    assert d["ranks"]["a"] == dict(isolated=1, restore=2, conflict=1)
    assert d["top_k"][0] == "c"
    assert v["interactions"]["a"]["b"] == v["interactions"]["b"]["a"] == pytest.approx(-1.6)
    assert d["scenes"]["wrist"]["interactions"]["a"]["b"] == pytest.approx(-3.2)
    assert ["a", "b"] in v["non_monotonic"]


def test_budget_stability_and_signed_pairs():
    params = dict(a=2, b=2, c=2, d=2, e=32)
    scenes = {
        "front": dict(full_mae=1, restore_gain=dict(a=.4, b=.3, c=.1, d=.9, e=.9),
                      interactions={"a": {"b": .1, "c": -.15}}),
        "wrist": dict(full_mae=2, restore_gain=dict(a=.8, b=.6, c=.2, d=-.1, e=1.8),
                      interactions={"a": {"b": .2, "c": -.3}}),
    }
    out = select_keep_layers(scenes, params, .1)
    assert QuantSpec(keep_bf16=out["keep_bf16"]).keep_bf16 == ("a", "c")
    assert out["kept_params"] == out["budget_params"] == 4
    assert out["normalized_gain"]["d"] < 0
    assert select_keep_layers(scenes, params, .1, interaction_weight=0)["keep_bf16"] == ("a", "b")
    assert select_keep_layers(scenes, params, .05, aggregation="mean")["keep_bf16"] == ("d",)


@pytest.mark.skipif(not triton_w4.available(), reason="requires CUDA and Triton")
def test_packed_triton_screen_and_restoration():
    model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256)).half().cuda()
    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.float16)
    spec = QuantSpec(kernel="triton")
    build = get_method("rtn").build
    s = LayerSelector(model, lambda m, tokens: build(m, spec, tokens), ["0", "2"])
    scores = s.screen({"view": x})
    assert all(0 < v < float("inf") for v in scores.values())
    assert all(q.kernel == "triton" for q in s.quant.values())
    torch.testing.assert_close(s.full_mae[0], (s.full(x).float() - model(x).float()).abs().mean())
    assert s.errors(s.layers, restore=True).item() == 0
