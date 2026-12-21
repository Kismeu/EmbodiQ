"""Fine-grained π0.5 attention selection. Run from repository root on one A800."""
import hashlib
import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from embodiq.quant.factorial import _metrics
from embodiq.quant.layer_selector import LayerSelector, select_keep_layers
from embodiq.quant.registry import get_method
from embodiq.quant.spec import QuantSpec
from layer_sensitivity import select
from pi05_cross_module_probe import PiStep
from real_weight_probe import PARAMS, checkpoint_reader, patch_tokens

DATA = Path("/workspace/piper_vla_datasets")
OUT = Path("results/pi05_fine_grained_selector_v1")
BUDGET = .05


@torch.no_grad()
def load():
    read = cache(checkpoint_reader())
    model = PiStep(read).eval().requires_grad_(False)
    stem = {k: read("PaliGemma.img." + k) for k in ("embedding.kernel", "embedding.bias", "pos_embedding")}
    read.cache_clear()
    blocks = defaultdict(list)
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Linear) and (".attn." in name or name.endswith((".q", ".kv", ".out"))):
            blocks[name.rsplit(".", 1)[0]].append(name)
    return model, stem, blocks


def frames(stem, task, count, seed):
    episodes = sorted((DATA / (task + "_in_bowl")).glob("episode_*"))
    chosen = [episodes[i] for i in torch.linspace(0, len(episodes)-1, count).round().int().tolist()]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn(3 * count, 50, 32, device="cuda", generator=rng).half()
    views = {task + "_" + c: (patch_tokens(stem.__getitem__, chosen, c), noise) for c in ("global", "wrist")}
    return views, [ep.name for ep in chosen]


def build(model, blocks):
    spec = QuantSpec("rtn", group_size=128, kernel="triton")
    builder = get_method(spec.method).build
    return LayerSelector(model, lambda layer, x: builder(layer, spec, x), sum(blocks.values(), []))


def timer(times):
    torch.cuda.synchronize()
    start = perf_counter()

    def mark(label):
        nonlocal start
        torch.cuda.synchronize()
        now = perf_counter()
        times[label] = now - start
        print(label, round(times[label], 4), flush=True)
        start = now
    return mark


def reference_selection(s, groups, budget, restore):
    units = []
    for layers in groups:
        err = s.errors(layers, restore=restore)
        score = (s.full_mae - err) if restore else err
        units.append(dict(layers=layers, params=sum(s.params[p] for p in layers),
                          gain=(score / s.full_mae).mean().item()))
    chosen, _ = select(units, budget)
    return [p for u in chosen for p in u["layers"]], units


@torch.no_grad()
def evaluate(s, policies, views):
    def predict(model, x, noise):
        return torch.cat([model(a, b) for a, b in zip(x.split(12), noise.split(12))])

    refs = {view: predict(s.fp, *inputs) for view, inputs in views.items()}
    results = {}
    for name, keep in policies.items():
        spec = QuantSpec(keep_bf16=tuple(keep), kernel="triton")
        model = s.mixed(spec.keep_bf16)
        outputs = {view: predict(model, *inputs) for view, inputs in views.items()}
        metrics = {v: _metrics(refs[v], outputs[v]) for v in views}
        metrics["pooled"] = _metrics(torch.cat(list(refs.values())), torch.cat(list(outputs.values())))
        results[name] = dict(keep_bf16=keep, kept_params=sum(s.params[p] for p in keep), metrics=metrics)
        print(name, results[name]["kept_params"], metrics["pooled"], flush=True)
    return results


def benchmark_screen(model, blocks, bread):
    """Independent timings including fresh RTN packing, after CUDA/Triton warm-up."""
    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = perf_counter()
        s = build(model, blocks)
        s.screen(bread, top_m=24)
        torch.cuda.synchronize()
        samples.append(perf_counter() - start)
        del s
    return samples


def run():
    times = {}
    mark = timer(times)
    manifest = json.loads((PARAMS.parent / "OPENPI_VERIFIED_FILES.json").read_text())
    files = {p: d["sha256"] for p, d in manifest["files"].items() if p.startswith("params/")}
    sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    model, stem, blocks = load()
    mark("load_weights")
    bread, dev = frames(stem, "bread", 2, 42)
    mark("bread_frames")
    s = build(model, blocks)
    mark("pack_and_cache")
    s.screen(bread, top_m=24)
    mark("first_screen")
    s.screen(bread, top_m=24)
    mark("stage1")
    diagnostics = s.verify(top_k=8)
    mark("stage2")
    fine = select_keep_layers(diagnostics["scenes"], s.params, BUDGET)
    mark("stage3")
    plain = select_keep_layers(diagnostics["scenes"], s.params, BUDGET, interaction_weight=0)
    isolated, singles = reference_selection(s, ([p] for p in s.params), fine["budget_params"], False)
    mark("isolated_baseline")
    coarse, groups = reference_selection(s, blocks.values(), fine["budget_params"], True)
    mark("coarse_baseline")
    policies = dict(uniform=[], isolated=isolated, coarse=coarse, fine=fine["keep_bf16"])
    # Freeze all policies before loading any held-out frames.
    eggplant, test = frames(stem, "eggplant", 51, 43)
    mark("eggplant_frames")
    results = evaluate(s, policies, eggplant)
    mark("held_out_replay")
    return dict(schema="pi05_fine_grained_selector_v1", device=torch.cuda.get_device_name(),
                torch_version=torch.__version__, checkpoint=str(PARAMS), revision=manifest["revision"],
                checkpoint_sha256=sha, hash_source="SHA256 of sorted JSON {params/path: manifest sha256}",
                quantizer="rtn", scope="attention", format="W4A16", group_size=128, kernel="triton",
                calibration_source="none", split=dict(selection=dev, test=test), frames=[0, 150, 300],
                seeds=dict(bread=42, eggplant=43), times_s=times, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                warm_pack_screen_s=benchmark_screen(model, blocks, bread),
                params=s.params, budget=BUDGET, taylor=s.scores, taylor_density=s.density,
                diagnostics=diagnostics, **fine,
                keep_without_interactions=plain["keep_bf16"], singles=singles, groups=groups, results=results)


def markdown(r):
    d, times, runs = r["diagnostics"], r["times_s"], r["results"]
    total = sum(r["params"].values())
    lines = ["# π0.5 逐层混合精度选层", "",
             f"{r['device']} · PyTorch {r['torch_version']} · RTN W4G128 Triton · "
             f"{len(r['params'])} 个投影 · {total:,} 个候选权重 · 5% 上限 {r['budget_params']:,}。", ""]

    def table(header, rows):
        lines.extend(["| " + header + " |", "|" + "---|" * (header.count("|") + 1)])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    lines.extend(["## 留出任务 eggplant_in_bowl", "",
                  "选层只看 bread_in_bowl 首尾 2 回合的全局和腕部画面，共 12 帧。"
                  "四套清单冻结后，评估 eggplant_in_bowl 全部 51 回合，同样取第 0、150、300 帧，每视角 153 张。"
                  "同一时刻两个视角与全部策略共享噪声，选层和评估种子分别为 42 和 43。", "",
                  "PiStep 在 t=1 输入单视角图像和噪声，比较 50×32 动作流速度与浮点参考的偏差。"
                  "本实验未输入语言或机器人状态，未执行完整去噪或闭环控制，无法推断任务成功率。", ""])
    labels = ["Uniform W4", "Isolated single-layer", "Coarse module (QbD-style)", "Fine + interaction"]
    views = ["eggplant_global", "eggplant_wrist", "pooled"]
    table("策略 | FP16 层数 | 保留权重 | 占比 | 全局 MAE | 腕部 MAE | 合并 MAE | 合并相对 L2",
          ([name, len(row["keep_bf16"]), f"{row['kept_params']:,}", f"{row['kept_params']/total:.3%}",
            *(f"{row['metrics'][v]['mae']:.7f}" for v in views), f"{row['metrics']['pooled']['rel_l2']:.3%}"]
           for name, row in zip(labels, runs.values())))
    mae = {k: v["metrics"]["pooled"]["mae"] for k, v in runs.items()}
    changes = [f"较 {label} {mae['fine']/v-1:+.2%}" for label, v in zip(labels[:-1], list(mae.values())[:-1])]
    lines.extend(["细粒度方案的合并 MAE " + "，".join(changes) + "。",
                  "", "## 选层规则与实际清单", "",
                  "SigLIP 27 块各 4 个投影，Gemma 和 Action Expert 各 18 块各 3 个投影（KV 合并）。"
                  "仅这些注意力权重计入预算。MLP、输入输出头等保持原精度。保留层为 FP16，接口字段沿用 keep_bf16。", "",
                  "孤立法遍历 216 个投影，粗模块法逐一恢复 63 个完整注意力块。"
                  "两者均按各视角相对全量化 MAE 归一化，取均值后按单位参数收益贪心选取。"
                  "细粒度法取双视角归一化恢复收益的较小值，排除非正收益层。"
                  "逐步扣除与已选层的平均归一化交互项，再按单位参数收益排序。5% 为共同上限，层和块不可拆分。", "",
                  f"关闭交互项后最终保留集合{'相同' if set(r['keep_bf16']) == set(r['keep_without_interactions']) else '不同'}。"
                  "交互项由浮点背景下的成对量化测得，用于启发式选层。", ""])
    for label, row in zip(labels, runs.values()):
        if row["keep_bf16"]:
            lines.extend([f"**{label}**  " + "、".join(row["keep_bf16"]), ""])

    a, b = d["scenes"].values()
    lines.extend(["## 总分与密度联合初筛的 24 层双向重放", "",
                  f"全量化 MAE 全局 {a['full_mae']:.7f}，腕部 {b['full_mae']:.7f}。"
                  "前向使用打包核。以每层 Wq + t·(Wfp−Wq) 在 t=0 处的直通梯度近似，"
                  "对联合平方 L2 损失反传一次，合并 Taylor 总分和单位参数密度各前 12 层，重合名额按密度递补。", "",
                  "e 为浮点背景下仅量化该层的 MAE，Δ 为全量化背景下仅恢复该层带来的 MAE 降幅。"
                  "两项排名均在 24 层内按双视角归一化均值计算，冲突为名次差绝对值。", ""])
    table("层 | Taylor | 每百万参数 Taylor | 全局 e | 腕部 e | 全局 Δ | 腕部 Δ | 孤立排名 | 恢复排名 | 冲突",
          ([p, f"{r['taylor'][p]:.5f}", f"{1e6*r['taylor_density'][p]:.5f}", *(f"{s[k][p]:.7f}" for k in ("isolated", "restore_gain")
                                          for s in (a, b)), *rank.values()]
           for p, rank in d["ranks"].items()))
    top = d["top_k"]
    conflict = max(d["ranks"], key=lambda p: d["ranks"][p]["conflict"])
    rank = d["ranks"][conflict]
    lines.extend([f"排名差异最大的是 {conflict}，孤立误差排第 {rank['isolated']}，恢复收益排第 {rank['restore']}。", "",
                  "## 恢复排名前 8 层的交互", "",
                  "Iij = eij − ei − ej + e₀，e₀ = 0。下表单位为 10⁻³ MAE，正值放大，负值抵消。"
                  "非单调对满足 eij < max(ei, ej)。", "",
                  " · ".join(f"{i} {p}" for i, p in enumerate(top, 1)), ""])
    for scene, data in d["scenes"].items():
        table(scene + " | " + " | ".join(str(i) for i in range(1, len(top)+1)),
              ([i, *(f"{1000*data['interactions'][p][q]:+.4f}" if p != q else "—" for q in top)]
               for i, p in enumerate(top, 1)))
        pairs = data["non_monotonic"]
        lines.extend([f"非单调对共 {len(pairs)} 组。 " + "、".join(f"{p} + {q}" for p, q in pairs), ""])
    lines.extend(["## A800 同步墙钟时间", "",
                  "first_screen 单独记录首次调用。stage1 在缓存就绪后独立重测一次，用这一次的分数选层。"
                  "stage2 执行 48 次单层、28 次双层前向。held_out_replay 包括浮点参考及四套策略。", ""])
    table("阶段 | 秒", ([name, f"{t:.6f}"] for name, t in times.items()))
    samples = r["warm_pack_screen_s"]
    lines.extend([f"首次打包建缓存和初筛共 {times['pack_and_cache']+times['first_screen']:.3f} 秒。"
                  f"缓存就绪后三阶段合计 {sum(times[k] for k in ('stage1','stage2','stage3')):.3f} 秒。"
                  f"上表计时段合计 {sum(times.values()):.3f} 秒，峰值张量显存 {r['peak_gib']:.2f} GiB。", "",
                  "另在运行时预热后独立复测 5 次，每次重新打包、缓存全部投影并反传一次。各次用时为 "
                  + "、".join(f"{t:.4f}" for t in samples) + f" 秒，中位数为 {median(samples):.4f} 秒。", "",
                  f"权重版本 {r['revision']}。按文件名排序的 params 校验清单摘要为 {r['checkpoint_sha256']}。", "",
                  "复现命令为 `PYTHONPATH=src python tools/pi05_fine_grained_selector.py`。"
                  "同名 JSON 包含逐层分数、全部 24 层重放、两个视角的交互矩阵、分组、回合 ID 和实际清单。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    report = run()
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    OUT.with_suffix(".md").write_text(markdown(report))
