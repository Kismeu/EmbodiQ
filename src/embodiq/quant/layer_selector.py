"""One reverse pass through the packed model, then exact mixed-precision replays."""
from itertools import combinations
from statistics import fmean

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._pytree import tree_leaves, tree_map

from embodiq.core.diagnose import _assemble, _calibrate
from embodiq.quant.factorial import _forward, _tensor


class _Restore(torch.autograd.Function):
    """At t=0 run the real kernel. Differentiate Wq + t*(Wfp-Wq) through rounding."""

    @staticmethod
    def forward(ctx, x, t, quant, weight, delta):
        ctx.save_for_backward(x, weight, delta)
        return quant(x)

    @staticmethod
    def backward(ctx, dy):
        x, weight, delta = ctx.saved_tensors
        # <dy.T @ x, delta> = <dy, x @ delta.T>, without an N x K gradient.
        dt = (dy.float() * F.linear(x, delta).float()).sum()
        return dy @ weight, dt, None, None, None


class _Probe(nn.Module):
    def __init__(self, layer, quant, t):
        super().__init__()
        self.quant, self.t = quant, t
        w = quant.dequantized() if hasattr(quant, "dequantized") else quant.weight
        self.weight = w.detach().to(layer.weight)
        self.delta = layer.weight.detach() - self.weight

    def forward(self, x):
        return _Restore.apply(x, self.t, self.quant, self.weight, self.delta)


def _rank(values):
    return {p: i for i, p in enumerate(sorted(values, key=values.get, reverse=True), 1)}


class LayerSelector:
    """build_quant(linear, calibration_tokens_or_None) returns one quantized layer."""

    @torch.no_grad()
    def __init__(self, fp_model, build_quant, layer_names, calibration=None):
        self.fp = fp_model
        self.layers = {p: fp_model.get_submodule(p) for p in layer_names}
        self.params = {p: m.weight.numel() for p, m in self.layers.items()}
        samples = _calibrate(fp_model, self.layers, (), calibration)[0] if calibration is not None else {}
        self.quant = {p: build_quant(m, samples.get(p)) for p, m in self.layers.items()}
        self.full = _assemble(fp_model, self.quant)
        self.gates = torch.zeros(len(self.layers), device=next(fp_model.parameters()).device, requires_grad=True)
        with torch.enable_grad():
            gates = self.gates.unbind()
        self.probe = _assemble(fp_model, {p: _Probe(m, self.quant[p], t)
                                         for (p, m), t in zip(self.layers.items(), gates)})

    def mixed(self, names, *, restore=True):
        base, replacements = (self.full, self.layers) if restore else (self.fp, self.quant)
        return _assemble(base, {p: replacements[p] for p in names})

    def _mae(self, y):
        diff = (y - self.reference).abs().reshape(len(y), -1).mean(1)
        return torch.stack([part.mean() for part in diff.split(self.sizes)])

    @torch.enable_grad()
    def screen(self, scenes, top_m=20):
        """Batch scene inputs and differentiate one joint squared L2 loss."""
        self.scenes = list(scenes)
        self.sizes = [len(tree_leaves(x)[0]) for x in scenes.values()]
        self.inputs = tree_map(lambda *xs: torch.cat(xs), *scenes.values())
        with torch.no_grad():
            self.reference = _tensor(_forward(self.fp, self.inputs)).float()
        y = _tensor(_forward(self.probe, self.inputs)).float()
        loss = (y - self.reference).square().sum()
        scores, = torch.autograd.grad(loss, self.gates, allow_unused=True)
        if scores is None:
            scores = torch.zeros_like(self.gates)
        self.full_mae = self._mae(y.detach())
        self.scores = dict(zip(self.layers, scores.abs().tolist()))
        self.density = {p: score / self.params[p] for p, score in self.scores.items()}
        # Keep both top halves. Fill overlap from the next densest layers.
        total = list(_rank(self.scores))[:(top_m + 1) // 2]
        self.top = list(dict.fromkeys([*total, *_rank(self.density)]))[:top_m]
        return self.scores

    @torch.no_grad()
    def errors(self, names, *, restore=False):
        """MAE vector in scene order, for one subset on the FP or quantized background."""
        return self._mae(_tensor(_forward(self.mixed(names, restore=restore), self.inputs)).float())

    def verify(self, top_k=8):
        """Measure 2M singles and K(K-1)/2 pairs, reusing the FP and full-Q outputs."""
        def rank(values):
            means = (values / self.full_mae.clamp_min(1e-12)).mean(1)
            return _rank(dict(zip(self.top, means.tolist())))

        isolated = torch.stack([self.errors([p]) for p in self.top])
        gains = self.full_mae - torch.stack([self.errors([p], restore=True) for p in self.top])
        rank_i, rank_r = rank(isolated), rank(gains)
        top = list(rank_r)[:top_k]
        pairs = {(a, b): self.errors([a, b]) for a, b in combinations(top, 2)}
        reports = {}
        for j, scene in enumerate(self.scenes):
            single = dict(zip(self.top, isolated[:, j].tolist()))
            gain = dict(zip(self.top, gains[:, j].tolist()))
            matrix = {p: {q: 0. for q in top} for p in top}
            non_monotonic = []
            for (a, b), values in pairs.items():
                e = float(values[j])
                matrix[a][b] = matrix[b][a] = e - single[a] - single[b]  # e0 = 0
                if e < max(single[a], single[b]):
                    non_monotonic.append([a, b])
            reports[scene] = dict(full_mae=float(self.full_mae[j]), isolated=single, restore_gain=gain,
                                  interactions=matrix, non_monotonic=non_monotonic)
        ranks = {p: dict(isolated=rank_i[p], restore=rank_r[p], conflict=abs(rank_i[p] - rank_r[p]))
                 for p in self.top}
        return dict(scenes=reports, ranks=ranks, top_k=top)


def select_keep_layers(scenes, params, keep_param_ratio=.05, *, aggregation="min", interaction_weight=1.):
    """Fuse gains relative to each scene's full-Q MAE. Charge each selected pair once."""
    rows = list(scenes.values())
    reduce = {"min": min, "mean": fmean}[aggregation]
    budget = int(sum(params.values()) * keep_param_ratio)
    gains = {p: reduce(r["restore_gain"][p] / max(r["full_mae"], 1e-12) for r in rows)
             for p in rows[0]["restore_gain"]}
    scores = {p: v for p, v in gains.items() if v > 0}
    keep, used = [], 0
    while scores:
        fits = [p for p, v in scores.items() if v > 0 and used + params[p] <= budget]
        if not fits:
            break
        best = max(fits, key=lambda p: scores[p] / params[p])
        keep.append(best)
        used += params[best]
        del scores[best]
        for p in scores:
            penalty = fmean(r["interactions"].get(best, {}).get(p, 0.) / max(r["full_mae"], 1e-12)
                            for r in rows)
            scores[p] -= interaction_weight * penalty
    return dict(keep_bf16=tuple(keep), kept_params=used, budget_params=budget, normalized_gain=gains)
