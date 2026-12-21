<h1 align="center">EmbodiQ</h1>
<p align="center"><strong>具身模型低比特量化统一测评、根因诊断与细粒度选层工作台</strong></p>
<p align="center">评得准（Validator 门禁 + 逐局配对） · 查得细（死通道/Hessian 根因 + 逐层交互 + 量程溢出） · 调得好（交互式预算导出） · 闭环验真（VLA-Adapter + OpenVLA-7B × LIBERO / LIBERO-Plus）</p>

<p align="center">
<a href="#核心能力">核心能力</a> · <a href="#已验证实验结果">实测结果</a> · <a href="#快速开始">快速开始</a> · <a href="#扩展新方法与基准">扩展接口</a> · <a href="#致谢">致谢</a>
</p>

---

## 核心能力

1. **严格可比性门禁（`embodiq validate` / `compare`）**：在 `PASS / WARN / FAIL` 之前强制执行 `VALID / INVALID` 校验，核对 `checkpoint_sha256`、配对键、量化算法/范围/格式/校准源/内核及切分隔离；同步统计逐局翻转矩阵 `n11 / n10 / n01 / n00` 与 McNemar 精确双侧 `p-value`。
2. **细粒度逐层敏感度与交互诊断（`LayerSelector`）**：替代粗粒度模块枚举，执行 **全量化反向 Taylor 初筛（`total ∪ taylor/numel`） → Top-M 双向精确回放（孤立误差 vs 恢复收益） → Top-K `K×K` 二阶交互矩阵 `I_ij = e_ij - e_i - e_j + e_0`**（π0.5 216 层全流程 `9.64s`；VLA-Adapter 345 活跃层全流程 `42.88s`）。
3. **校准脆弱性与量程溢出诊断（`CalibDriftProbe`）**：直接定位静态离线校准中的死通道缩放爆炸（`SmoothQuant` 保护修复带来 **`+90.00 pp`** 闭环恢复）、Hessian 秩亏过拟合（`GPTQ` 64→512 行在扰动下恢复 **`+22.22 pp`**）以及闭环 rollout 量程溢出（最高 **`1.5676×`**）。
4. **Fake-to-Real 硬件内核实测与 2×2 时延解耦**：同机实测 `BF16`、`tinygemm W4`、`triton W4`、`fp8_e4m3fn`、`smoothquant_int8` 的真实 `batch=1` P50/P95 延迟、打包存储与峰值显存，并在闭环中拆解数值误差与时延效应。
5. **离线 Apache ECharts 5.6.0 交互式工作台**：四步主流程（`模型与插件上传 → 新建评测 → 结果与对比 → 深度诊断`），内置 `1%–15%` 预算滑块、扰动类别拆解图、内核基准图，一键导出 `keep_bf16.json`。

---

## 已验证实验结果（本轮新增 1,018 回合真实闭环）

### 1. `VLA-Adapter` × `LIBERO-Long` (`libero_10`) 11 组闭环总榜（440 回合）

模型 `LIBERO-Long-Pro`，协议 `official.vla_adapter`，`tasks 0..9 × 4 trials = 40 eps/组`，种子 `42`。完整报告见 [closed_loop_vla_adapter_long_v1.md](results/closed_loop_vla_adapter_long_v1.md)。

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | p-value | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---|
| FP16 基线 | 97.50% (39/40) | — | — | — | 3036.9 | 100.0 | BASE |
| **SmoothQuant W8A8 (死通道保护+512行)** | **100.00% (40/40)** | **+2.50** | 39 / 0 / 1 / 0 | 1 | 1822.6 | 240+ | VALID / PASS |
| FP8 (E4M3FN) | 97.50% (39/40) | +0.00 | 39 / 0 / 0 / 1 | 1 | 1807.8 | 241.4 | VALID / PASS |
| **RTN + Fine+Interaction (21 层)** | **97.50% (39/40)** | **+0.00** | 39 / 0 / 0 / 1 | 1 | **1320.0** | 131.8 | VALID / **PASS** |
| Uniform RTN W4 | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 1299.9 | 127.9 | VALID / FAIL |
| RTN + Isolated Top-5% (24 层) | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 1335.5 | 132.2 | VALID / FAIL |
| GPTQ W4G128 (64行) | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 1314.9 | 127.6 | VALID / FAIL |
| GPTQ W4G128 (512行) | 90.00% (36/40) | -7.50 | 36 / 3 / 0 / 1 | 0.25 | 1314.9 | 127.6 | VALID / FAIL |
| AWQ W4G128 (512行验证) | 90.00% (36/40) | -7.50 | 36 / 3 / 0 / 1 | 0.25 | 1301.3 | — | VALID / FAIL |
| SmoothQuant (无保护, 64行) | 10.00% (4/40) | -87.50 | 4 / 35 / 0 / 1 | 5.82e-11 | 1822.6 | 243.2 | VALID / FAIL |
| SmoothQuant (无保护) + RTN 选层 | 5.00% (2/40) | -92.50 | 2 / 37 / 0 / 1 | 1.46e-11 | 1838.7 | 236.1 | VALID / FAIL |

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
