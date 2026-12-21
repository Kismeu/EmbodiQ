"""One π0.5 flow evaluation at t=1 on a single Piper view, without text."""
from functools import cache
import os
from math import pi
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from embodiq.core.diagnose import run_diagnosis, render_json
from real_weight_probe import BLOCK, FRAMES, GROUPS, checkpoint_reader, patch_tokens, projections

SCOPES = {
    "Vision": [f"vision.26.attn.{g}" for g in GROUPS] + ["head"],
    "LLM": ["llm.0.q", "llm.0.kv", "llm.0.out"],
    "Expert": ["expert.0.q", "expert.0.kv", "expert.0.out"],
}
METHODS = ("rtn", "gptq", "smoothquant", "fp8")


def linear(w, bias=None):
    layer = nn.Linear(*w.shape, bias=False, device="meta")
    layer.weight = nn.Parameter(w.T.half().contiguous(), requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias.half(), requires_grad=False)
    return layer


def dense(read, name):
    return linear(read(name + ".kernel"), read(name + ".bias"))


def norm(read, name):
    layer = nn.LayerNorm(1152, eps=1e-6, device="cuda")
    layer.weight.copy_(read(name + ".scale"))
    layer.bias.copy_(read(name + ".bias"))
    return layer


class VisionBlock(nn.Module):
    def __init__(self, read):
        super().__init__()
        self.pre = norm(read, BLOCK + "LayerNorm_0")
        self.attn = projections(read)
        self.post = norm(read, BLOCK + "LayerNorm_1")
        self.up, self.down = (dense(read, BLOCK + f"MlpBlock_0.Dense_{i}") for i in (0, 1))

    def forward(self, x):
        x = x + self.attn(self.pre(x).half())
        return x + self.down(F.gelu(self.up(self.post(x).half()), approximate="tanh"))


def modulation(read, name, cond):
    if cond is None:
        return (1 + read(name + ".scale"), 0, 1)
    prefix = name + "_1.Dense_0."
    scale, shift, gate = (cond @ read(prefix + "kernel") + read(prefix + "bias")).chunk(3, -1)
    return 1 + scale, shift, gate


def rms(x, mod):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=1e-6) * mod[0] + mod[1]).half()


class Branch(nn.Module):
    """Gemma and its smaller action expert share a 256-wide KV head."""
    def __init__(self, read, cond=None):
        super().__init__()
        tag = "" if cond is None else "_1"
        q, kv, out = (read("attn." + k + tag + ".w")
                      for k in ("q_einsum", "kv_einsum", "attn_vec_einsum"))
        self.q = linear(q.transpose(0, 1).flatten(1))
        self.kv = linear(kv.movedim(2, 0).flatten(1))
        self.out = linear(out.flatten(0, 1))
        self.pre = modulation(read, "pre_attention_norm", cond)
        self.post = modulation(read, "pre_ffw_norm", cond)
        self.up = linear(read("mlp" + tag + ".gating_einsum").transpose(0, 1).flatten(1))
        self.down = linear(read("mlp" + tag + ".linear"))

    def project(self, x):
        z = rms(x, self.pre)
        return self.q(z).unflatten(-1, (8, 256)).transpose(1, 2), self.kv(z)

    def finish(self, x, attention):
        x = x + self.pre[2] * self.out(attention)
        a, b = self.up(rms(x, self.post)).chunk(2, -1)
        return x + self.post[2] * self.down(F.gelu(a, approximate="tanh") * b)


class PiStep(nn.Module):
    def __init__(self, read):
        super().__init__()
        img = lambda k: read("PaliGemma.img." + k)
        self.vision = nn.Sequential(*(VisionBlock(lambda k: img(k)[i]) for i in range(27)))
        self.norm = norm(img, "Transformer.encoder_norm")
        self.head = dense(img, "head")
        self.action_in = dense(read, "action_in_proj")
        self.action_out = dense(read, "action_out_proj")

        phase = 2 * pi / (.004 * 1000 ** torch.linspace(0, 1, 512, device="cuda"))
        cond = torch.cat((phase.sin(), phase.cos()))
        for name in ("time_mlp_in", "time_mlp_out"):
            cond = F.silu(cond @ read(name + ".kernel") + read(name + ".bias"))
        llm = lambda k: read("PaliGemma.llm." + k)
        self.llm, self.expert = nn.ModuleList(), nn.ModuleList()
        for i in range(18):
            layer = lambda k: llm("layers." + k)[i]
            self.llm.append(Branch(layer))
            self.expert.append(Branch(layer, cond))
        self.final = modulation(llm, "final_norm", cond)

        angles = torch.arange(306, device="cuda")[:, None] / 10000 ** (torch.arange(128, device="cuda") / 128)
        self.cos, self.sin = angles.cos(), angles.sin()
        self.mask = torch.ones((306, 306), device="cuda", dtype=torch.bool)
        self.mask[:256, 256:] = False

    def rope(self, x):
        a, b = x.chunk(2, -1)
        return torch.cat((a * self.cos - b * self.sin, b * self.cos + a * self.sin), -1).half()

    def forward(self, patches, noise):
        x = self.head(self.norm(self.vision(patches)).half()).float()
        y = self.action_in(noise).float()
        for llm, expert in zip(self.llm, self.expert):
            q, kv = llm.project(x)
            aq, akv = expert.project(y)
            query = self.rope(torch.cat((q, aq), 2))
            key, value = torch.cat((kv, akv), 1).unsqueeze(1).chunk(2, -1)
            attn = F.scaled_dot_product_attention(query, self.rope(key), value, self.mask, enable_gqa=True)
            out = attn.transpose(1, 2).flatten(2)
            x, y = llm.finish(x, out[:, :256]), expert.finish(y, out[:, 256:])
        return self.action_out(rms(y, self.final))


@torch.inference_mode()
def case():
    read = cache(checkpoint_reader())
    episodes = sorted(FRAMES.glob("episode_*"))
    img = lambda k: read("PaliGemma.img." + k)
    cal = patch_tokens(img, episodes[:8])
    test = patch_tokens(img, episodes[-4:])
    wrist = patch_tokens(img, episodes[-4:], "wrist")
    rng = torch.Generator(device="cuda").manual_seed(42)
    noise = torch.randn(36, 50, 32, device="cuda", generator=rng).half()
    model = PiStep(read).eval()
    read.cache_clear()
    return dict(model=model, groups=SCOPES, methods=METHODS, measure=measure,
                inputs=(test, noise[24:]), calibration=(cal, noise[:24]),
                drift_inputs={"wrist": (wrist, noise[24:])}, probes=("head", "llm.0.kv", "expert.0.out"))


def measure(models, inputs):
    """Interleave batch-one forwards, rotating the first model each round."""
    inputs = tuple(t[:1] for t in inputs)
    names = list(models)
    samples = {name: [] for name in names}
    for model in models.values():
        for _ in range(6):
            model(*inputs)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(50):
        for name in names:
            start.record()
            models[name](*inputs)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
        names = names[1:] + names[:1]
    return {name: dict(zip(("p10", "p50", "p90"), np.percentile(row, (10, 50, 90)).tolist()))
            for name, row in samples.items()}


def markdown(report):
    rows, timing = report["methods"], report["timing"]
    ref = timing["fp16"]["p50"]
    lines = ["# π0.5 跨组件量化重放", ""]
    err = {name: row["conformance"]["real"]["rel_l2"] for name, row in rows.items()}
    lines += [f"同一 W4G128 Triton 核下，GPTQ 相对 RTN 的输出相对 L2 误差下降了 {1 - err['gptq']/err['rtn']:.2%}。"
              f"本次相对 L2 最小的是 {min(err, key=err.get)}，中位延迟最低的是 {min(timing, key=lambda k: timing[k]['p50'])}。",
              "", "## 测量范围", "",
              "- π0.5 base 来自 /workspace/models/openpi/pi05_base。按 OCDBT 索引读 Zarr FP32 数据，"
              "用 PyTorch 重放全部 27 个 SigLIP 块和 18 对 Gemma 与动作专家块。"
              "256 个图像 token 构成前缀，50 个动作 token 可见整个前缀及彼此。前缀不可见动作。",
              "- 单相机、无文本或状态提示，t=1，固定种子 42 的高斯噪声。"
              "比较一次前向的 50×32 速度预测。未积分完整去噪轨迹，未测闭环成功率。",
              f"- Piper {FRAMES} 按回合名排序，前 8 个回合校准、末 4 个回合留出，每回合取 0、150、300 帧。"
              "全局相机 24 帧校准、12 帧评估，腕部相机使用同一批留出时刻与噪声。",
              "- FP16 线性层，归一化和残差用 FP32。仅量化下列 11 个投影，合计 21,823,488 个权重。"
              "校准输入均来自 FP 参考前向。"]
    for g, paths in SCOPES.items():
        lines.append(f"- {g} 组覆盖 " + "、".join(f"`{p}`" for p in paths))

    def table(title, header):
        lines.extend(["", "## " + title, "", "| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)])

    table("留出帧上的误差与核一致性", ["方法", "MAE", "最大绝对误差", "相对 L2", "余弦", "Fake / FP 相对 L2", "真实 / Fake 相对 L2"])
    for name, row in rows.items():
        c = row["conformance"]
        r = c["real"]
        lines.append(f"| {name} | {r['mae']:.8f} | {r['max_abs_err']:.7f} | {r['rel_l2']:.5%} | {r['cos_sim']:.8f} | "
                     f"{c['fake']['rel_l2']:.5%} | {c['real_vs_fake']['rel_l2']:.5%} |")
    lines += ["", "RTN 和 GPTQ 使用 Triton W4G128，核内 BF16，Fake 用解码后的 FP16 权重。"
              "SmoothQuant 使用动态 W8A8 和 INT32 累加。FP8 使用真实 E4M3FN 编码和逐通道权重尺度，"
              "激活逐 token 缩放，在 A800 上反量化后执行 FP16 矩阵乘。两种 8 位方法的 Fake 都用 FP32 参考乘法。"]

    table("选中投影的存储与整次前向耗时", ["方法", "投影 MiB", "压缩比", "P10 ms", "P50 ms", "P90 ms", "P50 相对 FP16"])
    for name, t in timing.items():
        size = report["fp_bytes"] if name == "fp16" else rows[name]["bytes"]
        lines.append(f"| {name} | {size/2**20:.3f} | {report['fp_bytes']/size:.3f}× | "
                     f"{t['p10']:.3f} | {t['p50']:.3f} | {t['p90']:.3f} | {t['p50']/ref-1:+.2%} |")
    lines += ["", "存储按 11 个投影的权重及量化缓冲区计算，排除共同偏置。该比值仅适用于选中投影。"
              "其余层保持一致，耗时包含这些层和量化、解码开销。",
              "", f"{torch.cuda.get_device_name()}，PyTorch {torch.__version__}。共享 GPU，batch=1，"
              "取首个留出帧，在 GPU 上从已嵌入的图像块和噪声开始计时，到动作速度输出为止。"
              "固定时间条件已预计算，排除图片读取、切块、校准和构造。每种方法预热 6 次，"
              "轮换顺序交错测量 50 次，每次以 CUDA Event 同步。小幅差异可能受调度影响。"]

    factors = {name: r["factorial"] for name, r in rows.items()}
    for field, title in (("errors", "八种组合的 MAE"), ("main_effects", "主效应"), ("interactions", "二阶交互")):
        table(title, ["组合", *rows])
        for key in factors["rtn"][field]:
            lines.append(f"| {key} | " + " | ".join(f"{f[field][key]:.9f}" for f in factors.values()) + " |")
    lines += ["", "以全浮点输出为基准。主效应取该组开关的 MAE 平均差。"
              "二阶交互为 e11 − e10 − e01 + e00，对第三组状态等权平均。", "", "### 非单调组合", ""]
    for name, f in factors.items():
        if not f["non_monotonic"]:
            lines.append(f"- {name} 未观察到非单调组合。")
        for child in f["non_monotonic"]:
            for added in child.split("+"):
                parent = "+".join(g for g in child.split("+") if g != added)
                a, b = f["errors"][parent], f["errors"][child]
                if a > b:
                    lines.append(f"- {name} 在 {parent} 上再量化 {added}，MAE 从 {a:.9f} 降至 {b:.9f}，降幅 {1-b/a:.2%}。")

    table("各组件输出相对全局相机校准范围的漂移", ["方法", "输入", "投影", "超界个数", "clip_rate", "max_ratio", "p99_ratio"])
    for name, drift in {"fp16": report["fp_drift"], **{n: r["drift"] for n, r in rows.items()}}.items():
        for label, layers in drift.items():
            for path, d in layers.items():
                lines.append(f"| {name} | {label} | {path} | {round(d['clip_rate']*d['elements'])} | "
                             f"{d['clip_rate']:.6%} | {d['max_ratio']:.5f} | {d['p99_ratio']:.5f} |")
    lines += ["", "CalibDriftProbe 用 FP16 全局相机校准集上每个投影的输出绝对峰值作固定边界。"
              "clip_rate 表示输出越界比例。动态激活尺度会随 token 调整，实际量化饱和率需另测。"]

    table("2×2 闭环延迟计划", ["方法", "fp_fp", "q_fp", "fp_q", "q_q"])
    for name, r in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{r['schedule'][k]['delay_ms']:.3f} ms / {r['schedule'][k]['steps']} 步"
                     for k in ("fp_fp", "q_fp", "fp_q", "q_q")) + " |")
    lines += ["", "第一项为策略数值格式，第二项为时延来源。以实测 P50 经 InferenceDelay 映射到 20 Hz blocking。"
              "两档落在同一控制步时，该设置无法分辨毫秒差异。四格成功率均待仿真器测量，"
              "numeric_effect、timing_effect、net_effect、interaction 和排序反转均未估计。",
              "", "复现命令为 `CUDA_VISIBLE_DEVICES=1 python3 tools/pi05_cross_module_probe.py`。"
              "同目录 JSON 保留每项指标与四格计划。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = run_diagnosis(**case())
    out = Path(os.environ.get("PI05_OUTPUT", "results/pi05_cross_module_v1.md"))
    out.write_text(markdown(report), encoding="utf-8")
    out.with_suffix(".json").write_text(render_json(report) + "\n", encoding="utf-8")
    print(out, report["timing"])
