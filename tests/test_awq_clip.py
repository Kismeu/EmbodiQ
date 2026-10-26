"""AWQ clipping: which layers are clipped, and how a clipped layer is verified."""
import importlib.util
from pathlib import Path

import pytest
import torch

from embodiq.quant.swap import EXACT_REL_TOL, QUANTIZED_MIN_REL, quantized_reference

ROOT = Path(__file__).resolve().parents[1]


def _generator():
    spec = importlib.util.spec_from_file_location("generate_awq_artifact", ROOT / "tools/generate_awq_artifact.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_query_and_key_projections_are_never_clipped():
    clip = _generator().clip_layer
    for name in ("model.llm_backbone.llm.model.layers.0.self_attn.q_proj",
                 "model.llm_backbone.llm.model.layers.0.self_attn.k_proj",
                 "model.vision_backbone.featurizer.blocks.0.attn.qkv",
                 "action_head.model.mlp_resnet_blocks.4.q_proj",
                 "action_head.model.mlp_resnet_blocks.4.k_self"):
        assert not clip(name), name
    for name in ("model.llm_backbone.llm.model.layers.0.self_attn.v_proj",
                 "model.llm_backbone.llm.model.layers.0.self_attn.o_proj",
                 "model.llm_backbone.llm.model.layers.0.mlp.down_proj",
                 "model.vision_backbone.featurizer.blocks.0.mlp.fc2",
                 "model.vision_backbone.featurizer.blocks.0.attn.proj",
                 "action_head.model.mlp_resnet_blocks.4.v_self"):
        assert clip(name), name


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tinygemm int4 kernel needs CUDA")
@pytest.mark.parametrize("clip_factor", [None, 0.3])
def test_awq_layer_matches_its_reference_quantization(clip_factor):
    from embodiq.quant.qlinear import QuantLinear
    torch.manual_seed(0)
    linear = torch.nn.Linear(512, 256, bias=True).cuda().to(torch.bfloat16)
    w = linear.weight.detach().float()
    s = torch.rand(512, device="cuda") * 4 + 0.2  # AWQ-like spread (0.24-4.2 measured)
    g = 128
    clip = None if clip_factor is None else (w * s).reshape(256, -1, g).abs().amax(-1) * clip_factor
    w_hat = QuantLinear.from_linear(linear, g, input_scale=s, clip_max=clip).dequantized()
    ref = quantized_reference(w, s, clip, g)
    assert _rel(w_hat, ref) <= EXACT_REL_TOL  # the kernel reproduces the intended quantization
    assert _rel(ref, w) >= QUANTIZED_MIN_REL  # and it is a quantization
    # a wrong scale, or skipping the clip, is caught
    assert _rel(w_hat, quantized_reference(w, s.flip(0), clip, g)) > EXACT_REL_TOL
    if clip is not None:
        assert _rel(w_hat, quantized_reference(w, s, None, g)) > EXACT_REL_TOL


def test_scale_is_chosen_on_validation_rows_and_never_worse_than_rtn_there():
    from embodiq.quant.awq_search import search_input_scale
    torch.manual_seed(0)
    k = 256
    w = torch.randn(128, k)
    # calibration: a few channels look huge, the rest almost silent -> extreme scales
    x_cal = torch.randn(64, k) * 1e-3
    x_cal[:, :4] = torch.randn(64, 4) * 50
    mean_abs = x_cal.abs().mean(0)
    # held-out inputs use the "silent" channels normally
    x_val = torch.randn(64, k)
    act = {"samples": x_cal, "mean_abs": mean_abs}
    overfit = search_input_scale(w, act, group_size=128)
    chosen = search_input_scale(w, act, group_size=128, validation=x_val)
    assert overfit["selection"] == "calibration" and chosen["selection"] == "validation"
    assert overfit["ratio"] > 0  # the calibration rows alone pick a non-trivial scale
    assert chosen["validation_losses"][chosen["validation_losses"].index(min(chosen["validation_losses"]))] <= chosen["rtn_validation_loss"]
    ratios = [i / 20 for i in range(20)]
    picked_val_loss = chosen["validation_losses"][ratios.index(chosen["ratio"])]
    overfit_val_loss = chosen["validation_losses"][ratios.index(overfit["ratio"])]
    assert picked_val_loss <= chosen["rtn_validation_loss"] < overfit_val_loss
