"""Mixed precision: greedy unit selection, the spec's keep list and artifact binding."""
import importlib.util
import json

import pytest

from embodiq.quant.spec import QuantSpec, SkipReason, load_keep_list
from embodiq.pipeline import ROOT


def tool():
    spec = importlib.util.spec_from_file_location('layer_sensitivity', ROOT / 'tools/layer_sensitivity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_greedy_selection_by_gain_per_parameter_within_budget():
    units = [{'layers': ['a'], 'params': 100, 'gain': 1.0},     # 0.010 per param
             {'layers': ['b'], 'params': 10, 'gain': .5},       # 0.050
             {'layers': ['c'], 'params': 50, 'gain': .2},       # 0.004
             {'layers': ['d'], 'params': 5, 'gain': -.1}]       # harmful: never kept
    chosen, used = tool().select(units, budget_params=115)
    assert [u['layers'][0] for u in chosen] == ['b', 'a'] and used == 110


def test_keep_list_changes_identity_only_when_used(tmp_path):
    assert QuantSpec(method='rtn').spec_hash == '5ef2ddd0'      # unchanged from before mixed precision
    mixed = QuantSpec(method='rtn', keep_bf16=('x', 'y'))
    assert mixed.spec_hash != '5ef2ddd0' and mixed.id == 'rtn-w4g128-keep2'
    path = tmp_path / 'keep.json'
    path.write_text(json.dumps({'keep_bf16': ['y', 'x', 'x']}))
    assert load_keep_list(path) == ('x', 'y')
    path.write_text('[]')
    with pytest.raises(ValueError):
        load_keep_list(path)


def test_walker_keeps_named_layers_and_rejects_unknown_names():
    torch = pytest.importorskip('torch')
    from embodiq.quant.walker import plan_quantization
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.model = torch.nn.Module()
    model.language_model.model.layers = torch.nn.ModuleList(
        [torch.nn.ModuleDict({'q': torch.nn.Linear(256, 256), 'k': torch.nn.Linear(256, 256)})])
    names = ['language_model.model.layers.0.q', 'language_model.model.layers.0.k']
    report = plan_quantization({'model': model}, 'openvla', QuantSpec(keep_bf16=(names[0],)), enabled_scopes={'llm'})
    by = {r.name: r for r in report.layers}
    assert by[names[0]].decision == 'bf16' and by[names[0]].skip_reason == SkipReason.KEPT_SENSITIVE
    assert by[names[1]].decision == 'int4'
    with pytest.raises(ValueError, match='not quantizable'):
        plan_quantization({'model': model}, 'openvla', QuantSpec(keep_bf16=('language_model.typo',)),
                          enabled_scopes={'llm'})


def test_kept_layers_count_against_in_scope_compression():
    torch = pytest.importorskip('torch')
    from embodiq.quant.walker import plan_quantization
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.model = torch.nn.Module()
    model.language_model.model.layers = torch.nn.ModuleList([torch.nn.ModuleDict({'q': torch.nn.Linear(256, 256), 'k': torch.nn.Linear(256, 256)})])
    plain = plan_quantization({'model': model}, 'openvla', QuantSpec(), enabled_scopes={'llm'}).accounting()
    mixed = plan_quantization({'model': model}, 'openvla', QuantSpec(keep_bf16=('language_model.model.layers.0.q',)),
                              enabled_scopes={'llm'}).accounting()
    assert mixed['bits_per_param_in_scope'] == pytest.approx((plain['bits_per_param_in_scope'] + 16) / 2)
