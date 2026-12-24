# EmbodiQ

**具身模型量化诊断与配方工作台** —— 在相同任务与初始状态下，把低比特量化造成的闭环掉点定位到**层、步和原因**，并导出可直接用于部署的混合精度配方（`keep_bf16.json`）。

---

## 核心闭环

```text
embodiq doctor（实现体检）
   ↓
LayerSelector（逐层双向敏感度 + 跨层交互热力图） → 导出 keep_bf16.json
   ↓
embodiq evaluate / web（加载配方运行配对闭环评测）
   ↓
embodiq bench-kernel（同设备 batch=1 真实核耗时与显存实测）
   ↓
自动聚合至 /api/leaderboard 与统一报告页（含 n、95% CI、退化风险 ≤5% 门禁与失败归因）
```

---

## 10 分钟快速开始

### 1. 安装与环境预检

```bash
git clone <repo-url> && cd embodiq
pip install -e .

# 检查当前模型环境（依赖版本、tinygemm INT4 核、EGL 渲染、NVML）
embodiq doctor --family adapter
```

### 2. 启动本地 Web 工作台

```bash
embodiq web --port 8765
# 浏览器打开 http://127.0.0.1:8765/
```

工作台包含 4 个核心视图（数据 100% 由后端 `results/` 实时聚合，新增结果自动入榜）：
- **评测榜单**：按数据集、模型、硬件、量化方法及显存/延迟上限动态筛选，所有成功率强制展示 `n` 与 `95% CI`，退化风险以原版 FP16 成功局中量化后变失败的比例（阈值 `≤5%`）判定。
- **新建评测**：选择模型、量化方法与任务集合，并可直接加载选层器保存的 `keep_bf16.json` 配方发起闭环评测。
- **实验记录与诊断**：按「闭环评测报告 / 逐层与模块诊断 / 硬件核实测 / 平台运行记录」分组查看；支持失败归因、逐层选层与配方导出、8×8 跨层交互热力图、FP16 vs 量化激活漂移对照图、4 项自动化实现体检（Doctor）以及 Live 单回合视频回放。
- **模型与方法扩展**：注册/上传新模型、新量化方法或外部结果 JSON。

### 3. 命令行全流程示例

```bash
# 1) 跑一轮配对闭环评测（加载混合精度配方）
embodiq evaluate --model vla_adapter --suite libero_10 --trials 10 --seed 42 \
  --quant rtn --keep-bf16 results/vla_adapter_long_keep_fine.json --out results/my_run

# 2) 比较两次运行（输出 n11/n10/n01/n00、ΔSR 95% CI、McNemar p-value）
embodiq compare results/fp16_run results/my_run

# 3) 在本机 CUDA 设备实测真实 batch=1 核延迟与峰值显存（自动区分数据中心参考 / 端侧实测）
embodiq bench-kernel --checkpoint /path/to/checkpoint --iters 40

# 4) 重新打包离线演示快照（与 Live 工作台同源）
python3 tools/build_demo_data.py
```

---

## 扩展新模型与新量化方法（< 50 行）

### 接入新量化方法

在 `plugins/my_quant.py` 中注册量化回调（或在 Web「模型与方法扩展」页上传 `.py`）：

```python
from embodiq.quant.registry import register_quantizer

@register_quantizer("my_w4_method")
def apply_my_w4(model, spec, calibration=None):
    # 遍历目标线性层，跳过 spec.keep_bf16 中的高精度保护层
    for name, module in model.named_modules():
        if name in spec.keep_bf16:
            continue
        # 替换为你的低比特线性层实现
    return model
```

### 接入新模型（通过统一 Policy 接口）

```python
class MyPolicyAdapter:
    def reset(self, task_description: str) -> None:
        self.prompt = task_description

    def predict_action(self, obs: dict) -> list[float]:
        # obs 包含图像与本体状态，返回 7-DoF 动作向量
        return [0.0] * 7
```

---

## 硬件实测边界说明

- 当前默认内置的 `kernel_bench_vla_adapter_v1.json` 采集自 **NVIDIA A800-SXM4-80GB**，在榜单与报告中明确标注为 **数据中心参考（`datacenter_ref`）**，不代表边缘端侧已验证。
- 在 RTX 4090 / Jetson AGX Orin / Thor 等边缘设备上执行 `embodiq bench-kernel` 后，输出 JSON 会自动标记为 `edge` 并入榜对比。
 | VALID / FAIL |

### 2. `VLA-Adapter` × `LIBERO-Plus` 六类扰动闭环（72 任务主对比 + 36 任务校准消融，共 468 回合）

覆盖背景纹理、相机视角、语言改写、光照条件、物体布局、机械臂初始状态。完整报告见 [closed_loop_vla_adapter_liberoplus_v1.md](results/closed_loop_vla_adapter_liberoplus_v1.md)。

| 配置 | 成功率 | ΔSR (pp vs FP16) | n10 / n01 | p-value (重叠任务集) | 权重显存 (MiB) |
|---|---:|---:|---:|---:|---:|
| FP16 基线 (`n=72`) | 58.33% (42/72) | — | — | — | 3036.9 |
| **RTN + Fine+Interaction (21层, `n=72`)** | **59.72% (43/72)** | **+1.39** | 4 / 5 | 1 | **1316.7** |
| RTN + Isolated Top-5% (24层, `n=72`) | 55.56% (40/72) | -2.78 | 6 / 4 | 0.754 | 1316.9 |
| Uniform RTN W4 (`n=72`) | 54.17% (39/72) | -4.17 | 5 / 2 | 0.453 | 1299.9 |
| **SmoothQuant W8A8 (死通道保护+512行, `n=36`)** | **63.89% (23/36)** | **+0.00** | 2 / 2 | 1 | 1822.6 |
| GPTQ W4G128 (512行, `n=36`) | 58.33% (21/36) | -5.56 | 4 / 2 | 0.688 | 1314.9 |
| FP8 (E4M3FN, `n=36`) | 55.56% (20/36) | -8.33 | 4 / 1 | 0.375 | 1807.8 |
| AWQ W4G128 (512行验证, `n=36`) | 47.22% (17/36) | **-16.67** | 6 / 0 | **0.0312** | 1301.3 |
| GPTQ W4G128 (64行秩亏, `n=36`) | 36.11% (13/36) | **-27.78** | 10 / 0 | **0.00195** | 1314.9 |

> **关键发现（严格区分根因与方法表现）**：
> 1. **死通道缩放爆炸是 `SmoothQuant` 崩溃的真实根因**：`vla_adapter_long_calib_512.pt`（10 任务 512 行）中仍有 **89/596 层含死通道**；`src/embodiq/quant/smoothquant.py` 增加 `s=1` 死通道保护后，闭环成功率从 `10.00%` 飙升至 **`100.00%`**（`LIBERO-Long`），并在 `LIBERO-Plus` 上以 **-33.4% 峰值显存** 完全打平 `FP16`（`23/36 = 63.89%`）。
> 2. **Hessian 秩亏是 `GPTQ` 扰动崩溃的主因**：将校准集从 2 任务 64 行扩至 10 任务 512 行后，`GPTQ` 在 `LIBERO-Plus` 上由 `36.11%` 恢复至 `58.33%`（**`+22.22 pp`**），但干净 `LIBERO-Long` 由 `95.00%` 降至 `90.00%`（`-5.00 pp`）。
> 3. **细粒度选层在干净与扰动下保持一致性优势**：`n=72` 下 `RTN + Fine+Interaction (21层)` 相对 `Uniform RTN` 提升 **`+5.56 pp`**（`n01=6, n10=2, p=0.289`），相对 `Isolated Top-5%` 提升 **`+4.17 pp`**（`n01=4, n10=1, p=0.375`）。如实标注：目前为正向一致趋势，更大样本量才能达到 `p < 0.05`。

### 3. 跨架构闭环验证：`OpenVLA-7B`（自回归 7B Llama-2 VLA，30 回合）

报告见 [closed_loop_openvla7b_long_v1.md](results/closed_loop_openvla7b_long_v1.md)（`tasks 0..4 × 2 trials`，原生 PyTorch 2.2 SDPA）：

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---|
| FP16 基线 | 80.0% (8/10) | — | — | 14428.7 | 217.7 | BASE |
| Uniform RTN W4 | 60.0% (6/10) | **-20.00** | 5 / 3 / 1 / 1 | 5359.3 | 403.4 (`1.85×` 慢) | VALID / FAIL |
| FP8 (E4M3FN) | 60.0% (6/10) | **-20.00** | 5 / 3 / 1 / 1 | 8257.9 | 940.4 (`4.32×` 慢) | VALID / FAIL |

### 4. 真实硬件内核基准（A800-SXM4-80GB，`batch=1`）

报告见 [kernel_bench_vla_adapter_v1.md](results/kernel_bench_vla_adapter_v1.md)：

| 配置 | P50 (ms) | P95 (ms) | 相对 FP16 加速 | 权重+Buffer (MiB) | 压缩比 | 峰值显存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `fp16` (BF16) | **83.97** | **87.56** | **1.00×** | 2998.2 | 1.00× | 3629.3 |
| `rtn_tinygemm` (W4G128) | 115.27 | 116.72 | 0.73× | **1257.5** | **2.38×** | 3300.4 |
| `rtn_triton` (融合 W4G128) | 116.32 | 121.93 | 0.72× | **1257.5** | **2.38×** | 3748.9 |
| `fp8_e4m3fn` (FP16 回退) | 211.11 | 213.39 | 0.40× | 1774.6 | 1.69× | 3153.0 |
| `smoothquant_int8` (`_int_mm`) | 220.38 | 223.44 | 0.38× | 1777.8 | 1.69× | **2418.3 (-33.4%)** |

---

## 快速开始

```bash
git clone https://github.com/Kismeu/embodiq.git
cd embodiq
python -m pip install -e '.[ctl]'
```

离线体验交互式 Demo（已内置全部 10 份实测诊断报告，无需安装模型）：

```bash
python -m http.server 8000 --bind 127.0.0.1
# 打开 http://127.0.0.1:8000/demo/
```

启动本地网页工作台：

```bash
embodiq web --port 8765
```

运行配对对比与诊断 CLI：

```bash
embodiq compare results/closed_loop_vla_adapter_liberoplus_v1/fp16 results/closed_loop_vla_adapter_liberoplus_v1/rtn_fine_5pct
embodiq diagnose --provider pi05_cross_module_probe:case --out diagnosis.json --json
```

## 扩展新方法与基准

完整示例见 [docs/extending.md](docs/extending.md)，10 行装饰器即可注册自定义量化方法或基准环境。

## 致谢

感谢 OpenVLA、VLA-Adapter、FastWAM、openpi、LIBERO 与 LIBERO-plus 提供模型与仿真基础，第三方库说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
