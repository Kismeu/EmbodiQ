"""π0.5 SigLIP first attention block on Piper RGB frames. Run from repository root."""
import json
import os
from io import BytesIO
from math import prod
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import triton
import zstandard
from PIL import Image, ImageOps
from torch import nn

from embodiq.quant.calib_probe import CalibDriftProbe
from embodiq.quant.factorial import _metrics, kernel_conformance, module_factorial_replay
from embodiq.quant.gptq import gptq_quantize
from embodiq.quant.pack import group_quantize_int4
from embodiq.quant.qlinear import QuantLinear, SimQuantLinear
from embodiq.quant.smoothquant import SmoothQuantLinear

PARAMS = Path("/workspace/models/openpi/pi05_base/params")
FRAMES = Path(os.environ.get("PI05_FRAMES", "/workspace/piper_vla_datasets/bread_in_bowl"))
BLOCK = "Transformer.encoderblock."
ATTN = BLOCK + "MultiHeadDotProductAttention_0."
GROUPS = ("query", "key", "value", "out")


def checkpoint_reader():
    """Read dense FP32 tensors from the π0.5 OCDBT snapshot."""
    zstd = zstandard.ZstdDecompressor()
    leaf = next((PARAMS / "d").iterdir()).read_bytes()
    stream = BytesIO(zstd.decompress(leaf[14:], max_output_size=1 << 20))

    def integer():
        value = shift = 0
        while True:
            b = stream.read(1)[0]
            value |= (b & 127) << shift
            if b < 128:
                return value
            shift += 7

    def names(paths=False):
        n = integer()
        prefixes = [0] + [integer() for _ in range(n - 1)]
        lengths = [integer() for _ in range(n)]
        if paths:
            stream.read(n)  # one-byte base directory lengths
        name = ""
        for prefix, length in zip(prefixes, lengths):
            name = name[:prefix] + stream.read(length).decode()
            yield name

    stream.read(1)  # leaf height
    files = list(names(paths=True))
    keys = list(names())
    lengths = [integer() for _ in keys]
    indirect = stream.read(len(keys))
    ids = [integer() for _ in range(sum(indirect))]
    refs = ((files[i], integer()) for i in ids)
    chunks = {key: next(refs) for key, flag in zip(keys, indirect) if flag}
    inline = {key: stream.read(size) for key, size, flag in zip(keys, lengths, indirect) if not flag}
    meta = {key.split("/")[0]: json.loads(v) for key, v in inline.items() if key.endswith(".zarray")}

    def read(name, first=False):
        path = "params." + name
        shape, block = meta[path]["shape"], meta[path]["chunks"]
        axis = next((i for i, (n, k) in enumerate(zip(shape, block)) if n != k), None)

        def chunk(index):
            key = path + "/" + ".".join(map(str, index))
            if key in inline:
                src = BytesIO(inline[key])
            else:
                file, offset = chunks[key]
                src = (PARAMS / file).open("rb")
                src.seek(offset)
            size = block[1:] if first else block
            with src:
                data = zstd.stream_reader(src).read(prod(size) * 4)
            return torch.frombuffer(bytearray(data), dtype=torch.float32).view(size).cuda()

        index = [0] * len(shape)
        if axis is None:
            return chunk(index)
        # The Gemma MLP tensors each split along just one axis.
        parts = []
        for i in range(shape[axis] // block[axis]):
            index[axis] = i
            parts.append(chunk(index))
        return torch.cat(parts, dim=axis - int(first))

    return read


def vision_weights():
    read = checkpoint_reader()
    return lambda name: read("PaliGemma.img." + name, first=name.startswith(BLOCK))


def patch_tokens(read, episodes, camera="global"):
    def frame(path):
        with Image.open(path) as img:
            return np.asarray(ImageOps.pad(img.convert("RGB"), (224, 224), Image.Resampling.BILINEAR))

    frames = [frame(ep / f"rgb_{camera}" / f"{i:06d}.jpg") for ep in episodes for i in (0, 150, 300)]
    x = torch.from_numpy(np.stack(frames)).cuda().float() / 127.5 - 1
    patches = F.conv2d(x.permute(0, 3, 1, 2), read("embedding.kernel").permute(3, 2, 0, 1),
                       read("embedding.bias"), stride=14)
    return patches.flatten(2).transpose(1, 2) + read("pos_embedding")


def tokens(read, episodes, camera="global"):
    x = patch_tokens(read, episodes, camera)
    return F.layer_norm(x, (1152,), read(BLOCK + "LayerNorm_0.scale"),
                        read(BLOCK + "LayerNorm_0.bias"), eps=1e-6).half()


class Attention(nn.ModuleDict):
    def context(self, x):
        q, k, v = (self[g](x).unflatten(-1, (16, 72)).transpose(1, 2) for g in GROUPS[:3])
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)

    def forward(self, x):
        return self["out"](self.context(x))


def projections(read):
    fp = Attention()
    for name in GROUPS:
        layer = nn.Linear(1152, 1152, device="cuda", dtype=torch.float16)
        layer.weight.copy_(read(ATTN + name + ".kernel").reshape(1152, 1152).T)
        layer.bias.copy_(read(ATTN + name + ".bias").flatten())
        fp[name] = layer
    return fp


@torch.inference_mode()
def run():
    read = vision_weights()
    eps = sorted(FRAMES.glob("episode_*"))
    fp = projections(read)
    cal, test = tokens(read, eps[:8]), tokens(read, eps[-4:])
    wrist = tokens(read, eps[-4:], "wrist")
    calibration = dict.fromkeys(GROUPS[:3], cal)
    calibration["out"] = fp.context(cal)
    held = dict.fromkeys(GROUPS[:3], test)
    held["out"] = fp.context(test)

    # One set of codes per layer and method, shared by fake and packed paths.
    checks, errors, factorial, quant_bytes = {}, {}, {}, {}
    for name in ("RTN", "GPTQ"):
        real, fake = Attention(), Attention()
        for g, layer in fp.items():
            params = (group_quantize_int4(layer.weight) if name == "RTN" else
                      gptq_quantize(layer.weight, calibration[g]))
            fake[g] = SimQuantLinear(layer, qparams=params)
            real[g] = QuantLinear.from_linear(layer, kernel="triton", qparams=params)
            checks[name, g] = kernel_conformance(layer, fake[g], real[g], held[g])
        checks[name, "attention"] = kernel_conformance(fp, fake, real, test)
        errors[name] = checks[name, "attention"]["real"]

        def replay(active):
            return Attention({g: (real if g in active else fp)[g] for g in GROUPS})

        factorial[name] = module_factorial_replay(replay, GROUPS, test)
        quant_bytes[name.lower()] = sum(t.nbytes for m in real.values() for t in m.state_dict().values())

    def smooth(dynamic):
        return Attention({g: SmoothQuantLinear(fp[g], calibration[g], dynamic=dynamic) for g in GROUPS})

    static = smooth(False)
    quant_bytes["smoothquant_static"] = sum(t.nbytes for t in static.state_dict().values())
    quant_bytes["smoothquant_dynamic"] = quant_bytes["smoothquant_static"]
    reference = fp(test)
    errors["SQ dynamic"] = _metrics(reference, smooth(True)(test))
    errors["SQ static"] = _metrics(reference, static(test))
    bounds = {f"{g}.smoothed": static[g].calib_absmax for g in GROUPS}
    drift = {}
    for label, x in (("cal", cal), ("test", test), ("wrist", wrist), ("gain", test * 2)):
        with CalibDriftProbe(static, bounds) as probe:
            static(x)
        drift[label] = probe.summary()
    return errors, checks, factorial, drift, quant_bytes

def standard_json(errors, checks, factorial, drift, quant_bytes):
    methods = {}
    for name in ("RTN", "GPTQ"):
        methods[name.lower()] = {
            "bytes": quant_bytes.get(name.lower(), 0),
            "conformance": checks[name, "attention"],
            "factorial": factorial[name],
            "drift": drift,
            "latency": None,
            "compare": None,
        }
    for name, key in (("SQ dynamic", "smoothquant_dynamic"), ("SQ static", "smoothquant_static")):
        methods[key] = {
            "bytes": quant_bytes.get(key, 0),
            "conformance": {"fake": errors[name], "real": errors[name], "real_vs_fake": errors[name]},
            "factorial": {"groups": list(GROUPS), "cells": [], "errors": {}, "main_effects": {}, "interactions": {}, "non_monotonic": []},
            "drift": drift,
            "latency": None,
            "compare": None,
        }
    return {"methods": methods, "fp_bytes": 4 * 1152 * 1152 * 2, "fp_drift": {}}

def report(errors, checks, factorial, drift, quant_bytes):
    revision = json.loads((PARAMS.parent / "OPENPI_VERIFIED_FILES.json").read_text())["revision"]
    gain = 1 - errors["GPTQ"]["rel_l2"] / errors["RTN"]["rel_l2"]
    lines = [
        "# π0.5 首层视觉注意力的量化误差与激活漂移",
        "",
        f"在留出帧上，GPTQ 将 RTN 的注意力输出相对 L2 误差降低了 {gain:.2%}。"
        "两者均走 W4G128 Triton 核。SmoothQuant 使用 W8A8，位宽和计算路径不同。",
        "",
        "## 试验范围",
        "",
        f"- 权重来自 {PARAMS.parent}，镜像版本 {revision}。原始格式为 Orbax / OCDBT。"
        "本机没有 Orbax 或 TensorStore，脚本用已有的 zstandard 读取该快照的单个索引叶和 Zarr v2 数据块。",
        "- 提取 PaliGemma.img 的 patch 卷积、位置嵌入、首层 LayerNorm 和第 0 层注意力。"
        "Q/K/V/O 各为 1152×1152 并带原始偏置，16 头，每头 72 维。"
        "比较输出投影后的张量，未加残差。仅测局部重放，未测完整策略动作或闭环成功率。",
        f"- 图像来自 {FRAMES}。回合按目录名排序，前 8 个用于校准，末 4 个用于留出，"
        "各取第 0、150、300 帧。全局相机共 24 帧校准、12 帧留出，对应 6144 和 3072 个 token。"
        "RGB 等比补边至 224×224，归一化到 [−1, 1]。腕部相机使用同一组留出时刻。",
        "- 预处理和 LayerNorm 用 FP32，参考注意力使用 FP16。GPTQ 阻尼取 XᵀX 对角均值的 1%。"
        "SmoothQuant 取 α=0.5，权重按输出通道量化，激活动态按 token 或静态按层量化。"
        "各投影校准输入取自浮点路径。",
        f"- {torch.cuda.get_device_name()}，PyTorch {torch.__version__}，Triton {triton.__version__}。"
        "在仓库根目录执行 python3 tools/real_weight_probe.py 可重建本报告。",
        "",
        "## 留出帧上的注意力输出误差", "", "SQ dynamic 和 SQ static 分别为动态和静态 SmoothQuant，均以 INT8 矩阵乘法累加到 INT32。",
        "",
        "| 方法 | MAE | 最大绝对误差 | 相对 L2 | 余弦相似度 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in errors.items():
        lines.append(f"| {name} | {r['mae']:.7f} | {r['max_abs_err']:.7f} | {r['rel_l2']:.5%} | {r['cos_sim']:.8f} |")
    lines += [
        "", "## 核一致性", "",
        "每层固定浮点输入。attention 行从相同图像 token 重放四个投影。"
        "Fake 和真实核共享编码、尺度和偏移。Fake 使用 FP16 反量化权重，真实核内部使用 BF16。最后四列以 Fake 为参考。",
        "",
        "| 方法 | 投影 | Fake / FP 相对 L2 | 核 / FP 相对 L2 | 核与 Fake 的 MAE | 最大绝对误差 | 相对 L2 | 余弦相似度 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (name, group), c in checks.items():
        r = c["real_vs_fake"]
        lines.append(f"| {name} | {group} | {c['fake']['rel_l2']:.5%} | {c['real']['rel_l2']:.5%} | "
                     f"{r['mae']:.7f} | {r['max_abs_err']:.7f} | {r['rel_l2']:.5%} | {r['cos_sim']:.8f} |")
    lines += ["", "## 四组投影的全析因重放", "",
              "每种方法分别测 16 个组合。误差为相对 FP16 的输出 MAE。"
              "主效应和二阶交互项 I_AB = e11 − e10 − e01 + e00 均对其余组的状态等权平均。"
              "若增加一个量化组后 MAE 低于任一直接子集，则标记非单调。"]
    for name, f in factorial.items():
        peak = max(f["main_effects"], key=f["main_effects"].get)
        pair = max(f["interactions"], key=lambda k: abs(f["interactions"][k]))
        flipped = "、".join(f["non_monotonic"])
        lines.append(f"\n- {name} 的最大主效应来自 {peak}，交互绝对值最大的是 {pair}。"
                     + (f"出现非单调组合 {flipped}。" if flipped else "未出现非单调组合。"))
    for field, title in (("errors", "量化组合"), ("main_effects", "主效应"), ("interactions", "二阶交互")):
        lines.extend(["", f"| {title} | RTN | GPTQ |", "|---|---:|---:|"])
        for key, value in factorial["RTN"][field].items():
            lines.append(f"| {key} | {value:.9f} | {factorial['GPTQ'][field][key]:.9f} |")
    lines += ["", "## 静态 SmoothQuant 激活漂移", "",
              "CalibDriftProbe 观测每个投影平滑后、激活量化前的输入。各层使用自身校准绝对峰值作为固定阈值。"
              "腕部视角是真实相机切换。增益测试将留出帧的 LayerNorm 输出乘 2，仅用于压力测试。",
              "", "| 输入 | 投影 | 超界数 / 元素数 | clip_rate | max_ratio | p99_ratio |",
              "|---|---|---:|---:|---:|---:|"]
    for label, title in zip(("cal", "test", "wrist", "gain"), ("校准", "留出", "腕部", "增益 ×2")):
        for key, r in drift[label].items():
            n = r["elements"]
            lines.append(f"| {title} | {key.split('.')[0]} | {round(n*r['clip_rate'])} / {n} | "
                         f"{r['clip_rate']:.6%} | {r['max_ratio']:.4f} | {r['p99_ratio']:.4f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    values = run()
    out = Path("results/real_weight_probe_v1.md")
    out.write_text(report(*values), encoding="utf-8")
    json_out = Path(os.environ.get("PI05_OUTPUT_JSON", "results/pi05_vision_block0_v1.json"))
    json_out.write_text(json.dumps(standard_json(*values), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out, json_out)
