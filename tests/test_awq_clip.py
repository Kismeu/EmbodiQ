"""AWQ clipping: which layers are clipped, and how a clipped layer is verified."""
import importlib.util
from pathlib import Path

import pytest
import torch

from embodiq.quant.swap import INT4_REL_ERR_BAND, clipped_reference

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
                 "model.vision_backbone.featurizer.blocks.0.attn.qkv"):
        assert not clip(name), name
    for name in ("model.llm_backbone.llm.model.layers.0.self_attn.v_proj",
                 "model.llm_backbone.llm.model.layers.0.self_attn.o_proj",
                 "model.llm_backbone.llm.model.layers.0.mlp.down_proj",
                 "model.vision_backbone.featurizer.blocks.0.mlp.fc2",
                 "model.vision_backbone.featurizer.blocks.0.attn.proj"):
        assert clip(name), name


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tinygemm int4 kernel needs CUDA")
def test_clipped_layer_is_verified_against_its_clipped_weight():
    from embodiq.quant.qlinear import QuantLinear
    torch.manual_seed(0)
    linear = torch.nn.Linear(512, 256, bias=True).cuda().to(torch.bfloat16)
    w = linear.weight.detach().float()
    s = torch.rand(512, device="cuda") + 0.5
    g = 128
    group_max = (w * s).reshape(256, -1, g).abs().amax(-1)
    clip = group_max * 0.3  # far harsher than search_clip's max_shrink, to force a large weight error
    q = QuantLinear.from_linear(linear, g, input_scale=s, clip_max=clip)
    w_hat = q.dequantized()
    reference = clipped_reference(w, s, clip, g)
    lo, hi = INT4_REL_ERR_BAND
    assert _rel(w_hat, w) > hi  # the old check would reject this intended clip
    assert lo <= _rel(w_hat, reference) <= hi  # quantization error alone is in band
    # a wrong scale is still caught
    wrong = clipped_reference(w, s.flip(0), clip, g)
    assert _rel(w_hat, wrong) > hi
