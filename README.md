<h1 align="center">EmbodiQ</h1>
<p align="center"><strong>具身模型低比特量化统一测评与细粒度选层诊断工作台</strong></p>
<p align="center">评得准（Validator 门禁 + 逐局配对） · 查得细（逐层双向敏感度 + 交互热力图 + 量程溢出） · 调得好（交互式预算导出） · 闭环验真（真实 MuJoCo / LIBERO / LIBERO-Plus）</p>

<p align="center">
<a href="#核心能力">核心能力</a> · <a href="#已验证实验结果">实测结果</a> · <a href="#快速开始">快速开始</a> · <a href="#扩展新方法与基准">扩展接口</a> · <a href="#致谢">致谢</a>
</p>

---

## 核心能力

1. **严格可比性门禁（`embodiq validate` / `compare`）**：在 `PASS / WARN / FAIL` 之前强制执行 `VALID / INVALID` 校验，核对 `checkpoint_sha256`、配对键、量化算法/范围/格式/校准源/内核以及切分隔离；同步统计逐局翻转矩阵 `n11 / n10 / n01 / n00` 与 McNemar 检验 `p-value`，避免聚合成功率掩盖隐性退化。
2. **细粒度逐层敏感度与交互诊断（`LayerSelector`）**：替代粗粒度模块枚举，在百层级别完成 **全量化反向 Taylor 初筛（`total ∪ taylor/numel`） → Top-M 双向精确回放（孤立误差 vs 恢复收益） → Top-K `K×K` 二阶交互矩阵 `I_ij = e_ij - e_i - e_j + e_0`**（在 π0.5 216 层上初筛 `0.554s`，含交互全流程 `9.64s`；在 VLA-Adapter 345 活跃层上全流程 `42.88s`）。
3. **校准量程溢出检测（`CalibDriftProbe`）**：追踪推理与闭环 rollout 激活峰值相对 FP16 校准上限的倍数（`max_ratio`）与截断比例（`clip_rate`），定位静态离线校准在闭环走偏后的失效层。
4. **2×2 数值 × 时延效应解耦**：在真实闭环仿真中拆解低精度数值误差与 `batch=1` 推理延迟各自对任务成功率与步数的影响，并如实报告低比特打包显存与真实 kernel 延迟。
5. **离线 Apache ECharts 5.6.0 交互式工作台**：四步主流程（`模型与插件上传 → 新建评测 → 结果与对比 → 深度诊断`），内置 `1%–15%` 预算滑块与层勾选器，一键导出 `keep_bf16.json`。

---

## 已验证实验结果

### 1. 干净长程 vs 扰动分布偏移：统计显著的排名反转（共 536 回合）

同一模型 `VLA-Adapter (LIBERO-Long-Pro)`、同一份干净任务校准激活 `results/vla_adapter_long_calib.pt`（596 活跃层）、同一随机种子 `42`。

#### A. `LIBERO-Long` (`libero_10`) 干净闭环榜单（320 回合，40 eps/组）

完整报告见 [closed_loop_vla_adapter_long_v1.md](results/closed_loop_vla_adapter_long_v1.md)。

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | p-value | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---|
| FP16 基线 | 97.50% (39/40) | — | — | — | 3036.9 | 100.0 | BASE |
| FP8 (E4M3FN) | 97.50% (39/40) | +0.00 | 39 / 0 / 0 / 1 | 1 | 1807.8 | 241.4 | VALID / PASS |
| **RTN + Fine+Interaction (21 层)** | **97.50% (39/40)** | **+0.00** | **39 / 0 / 0 / 1** | 1 | **1320.0** | 131.8 | VALID / **PASS** |
| Uniform RTN W4 | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 1299.9 | 127.9 | VALID / FAIL |
| RTN + Isolated Top-5% (24 层) | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 1335.5 | 132.2 | VALID / FAIL |
| GPTQ W4G128 | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 1314.9 | 127.6 | VALID / FAIL |
| SmoothQuant W8A8 | 10.00% (4/40) | -87.50 | 4 / 35 / 0 / 1 | 5.821e-11 | 1822.6 | 243.2 | VALID / FAIL |
| SmoothQuant + RTN-Fine (20 层) | 5.00% (2/40) | -92.50 | 2 / 37 / 0 / 1 | 1.455e-11 | 1838.7 | 236.1 | VALID / FAIL |

#### B. `LIBERO-Plus` 六类扰动闭环榜单（216 回合，36 个扰动场景/组）

覆盖背景纹理、相机视角、语言改写、光照条件、物体布局、机械臂初始状态（每类 6 个任务）。完整报告见 [closed_loop_vla_adapter_liberoplus_v1.md](results/closed_loop_vla_adapter_liberoplus_v1.md)。

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | p-value (vs FP16) | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---|
| FP16 基线 | 63.89% (23/36) | — | — | — | 3036.9 | 99.0 | BASE |
| **RTN + Fine+Interaction (21 层)** | **66.67% (24/36)** | **+2.78** | 22 / 1 / 2 / 11 | 1 | 1316.7 | 131.4 | VALID / FAIL |
| Uniform RTN W4 | 61.11% (22/36) | -2.78 | 22 / 1 / 0 / 13 | 1 | 1299.9 | 128.7 | VALID / FAIL |
| RTN + Isolated Top-5% (24 层) | 61.11% (22/36) | -2.78 | 20 / **3** / **2** / 11 | 1 | 1316.9 | 128.2 | VALID / FAIL |
| FP8 (E4M3FN) | 55.56% (20/36) | -8.33 | 19 / 4 / 1 / 12 | 0.375 | 1807.8 | 238.8 | VALID / FAIL |
| **GPTQ W4G128** | **36.11% (13/36)** | **-27.78** | 13 / **10** / 0 / 13 | **0.001953** | 1314.9 | 127.3 | VALID / FAIL |

> **核心实证发现**：
> 1. **干净与扰动下出现统计显著排名反转**：`GPTQ W4G128` 在干净 `LIBERO-Long` 与 `RTN` 持平（均 `38/40 = 95.00%`），但进入 `LIBERO-Plus` 扰动后暴跌至 **`13/36 = 36.11%`**（vs `FP16`: **`p = 0.001953`**；vs 同位宽 `Uniform RTN`: **`ΔSR = -25.00 pp, p = 0.01172`**），退化集中在光照（`4/6 → 1/6`）、物体布局（`4/6 → 1/6`）与语言改写（`5/6 → 3/6`）。
> 2. **逐局配对揭露聚合指标掩盖的翻转**：`Uniform RTN` 与 `RTN + Isolated` 总成功率同为 `22/36 (61.11%)`，但 `Isolated` 存在 5 局翻转（`n10=3, n01=2`），而 `Uniform` 仅 1 局（`n10=1, n01=0`）。
> 3. **离线误差与闭环表现严重脱节**：离线单帧误差最小的 `SmoothQuant W8A8` 在干净 `LIBERO-Long` 崩塌至 `10.00%`（`p = 5.82e-11`），且针对 W4A16 选出的 `keep_bf16` 无法跨范式挽救 W8A8 激活量化；`tinygemm` W4 压缩权重 `2.3×`，但 `batch=1` 下反量化开销使 P50 从 `~100 ms` 升至 `~131 ms`。

### 2. 其他已归档实测报告

- **VLA-Adapter × `LIBERO-Long` 345 层选层与 rollout 量程溢出**：[vla_adapter_long_selector_v1.md](results/vla_adapter_long_selector_v1.md)（`layers.10.mlp.down_proj` 溢出达 **`1.5676×`**）。
- **VLA-Adapter × `LIBERO-Spatial` 2×2 延迟解耦切片（80 回合）**：[closed_loop_vla_adapter_spatial_v1.md](results/closed_loop_vla_adapter_spatial_v1.md)（`fp_fp / q_fp / fp_q / q_q` 均 `20/20`，真实压缩 `2,800 → 1,060 MiB`，100ms 阻塞延迟使平均步数由 `97.8` 增至 `126.8`）。
- **π0.5 216 层细粒度选层与留出任务泛化验证**：[pi05_fine_grained_selector_v1.md](results/pi05_fine_grained_selector_v1.md)（发现 `llm.0.out` 孤立 #2 vs 全量化恢复 #24 的强排名反转及 7 对非单调层对）。
- **历史基线 24,000 回合逐局配对审计**：[paired_compare_v1.md](results/paired_compare_v1.md)（覆盖 12 格位 × 2,000 局，18,000 对配对比较）。

---

## 支持矩阵

| 维度 | 当前支持 |
| :--- | :--- |
| 量化方法（统一注册表） | `fp16` (BF16 基线)、`rtn` (W4G128)、`rtn_mixed`、`gptq` (W4G128)、`smoothquant` (W8A8)、`fp8` (E4M3FN)、`awq` / `hsa`（需绑定量化 artifact） |
| 具身模型 | `VLA-Adapter`（闭环实测）、`OpenVLA`、`FastWAM`、`π0.5`（离线回放 + 选层）、`remote` WebSocket 策略 |
| 仿真基准 | `LIBERO`（4 suites）、`LIBERO-plus`（7 类扰动冻结子集 `configs/benchmarks/liberoplus_subset_v1.json`） |

---

## 快速开始

```bash
git clone https://github.com/Kismeu/embodiq.git
cd embodiq
python -m pip install -e '.[ctl]'
```

无需安装模型即可离线体验交互式 Demo（含 ECharts 诊断与预算器）：

```bash
python -m http.server 8000 --bind 127.0.0.1
# 打开 http://127.0.0.1:8000/demo/
```

启动完整本地网页工作台（连接服务器时通过 SSH 端口转发 `ssh -L 8765:127.0.0.1:8765`）：

```bash
embodiq web --port 8765
```

运行配对对比与诊断 CLI：

```bash
embodiq compare results/closed_loop_vla_adapter_liberoplus_v1/fp16 results/closed_loop_vla_adapter_liberoplus_v1/gptq
embodiq diagnose --provider pi05_cross_module_probe:case --out diagnosis.json --json
```

---

## 扩展新方法与基准

完整示例见 [docs/extending.md](docs/extending.md)，只需 10 行装饰器即可注册：

```python
from embodiq.quant.registry import register_method
from embodiq.benchmarks.registry import register_benchmark

@register_method("static_e4m3", w_bit=8, format="fp8")
def static_e4m3(layer, spec, inputs):
    from embodiq.quant.fp8 import FP8Linear
    return FP8Linear(layer, inputs, dynamic=False, simulated=spec.simulated)

@register_benchmark("pick")
def episodes(rows):
    for task, idx, reward in rows:
        yield "pick", task, idx, reward > 0
```

## 致谢

感谢 OpenVLA、VLA-Adapter、FastWAM、openpi、LIBERO 与 LIBERO-plus 提供模型与仿真基础，第三方库说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
