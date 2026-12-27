# EmbodiQ

**面向具身操作模型（VLA / World-Action Models）的统一量化评测与诊断平台**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-1E3A8A?style=flat-square)](https://kismeu.github.io/EmbodiQ/)
[![Benchmarks](https://img.shields.io/badge/Paired%20Episodes-25%2C496-0F766E?style=flat-square)](https://kismeu.github.io/EmbodiQ/#leaderboard)
[![Models](https://img.shields.io/badge/Models-VLA--Adapter%20%7C%20FastWAM%20%7C%20OpenVLA--7B-334155?style=flat-square)](https://kismeu.github.io/EmbodiQ/#leaderboard)

> **免连服务器在线体验**：直接访问 **[https://kismeu.github.io/EmbodiQ/](https://kismeu.github.io/EmbodiQ/)** 即可交互式浏览完整 `Blueprint` 榜单、3D MuJoCo 机械臂仿真回放、`2:1` 双机位视频与逐步 `Rollout` 动作检查器，并支持在浏览器内直接校验与预览自己的评测结果。

![EmbodiQ v4 Hero & Interactive 3D MuJoCo Simulation](docs/media/v4_hero_3d.png)

---

## 为什么做 EmbodiQ？

具身操作策略在端侧低比特量化部署中，传统“只看平均成功率”的评测存在三类盲区：

1. **平均分掩盖真实退化**：量化后新增成功的回合会抵消原本 `FP16` 能完成却退化失败的回合。EmbodiQ 强制在**同一任务、同一随机种子与同一初始状态哈希（`init_sha256`）**下做逐局配对统计（`n11 / n10 / n01 / n00`），以单侧 95% Clopper-Pearson 上界判定退化风险。
2. **孤立单层打分与闭环交互脱节**：单层孤立敏感度无法捕捉多层同时量化时的跨层误差放大。EmbodiQ 提供逐层双向敏感度扫描（正向单层误差 vs 全量化背景下的反向恢复收益）与跨层二阶交互修正，直接导出可执行的混合精度配方（`keep_bf16.json`）。
3. **离线压缩比不等于端侧真实延迟与显存**：在 `batch = 1` 闭环单帧推理下，反量化开销、视觉编码与 KV 缓存常导致 4-bit 权重实际推理慢于 FP16。EmbodiQ 将闭环成功率与真实核延迟（P50/P95）和峰值/稳态显存统一纳入 Pareto 前沿分析。

---

## 核心功能与界面一览

### 1. 多模型 × 多基准配对榜单（`LIBERO` / `LIBERO-Plus` / `SIMPLER` / `CALVIN`）
- 覆盖 **3 个基座模型**（`VLA-Adapter`、`FastWAM`、`OpenVLA-7B`）、**4 大基准标签页**（含 `LIBERO` 四套件 `Spatial / Object / Goal / Long` 与 `LIBERO-Plus` 扰动鲁棒性，`SIMPLER` 与 `CALVIN` 开放标准接入）及 **7 种标准量化方案**（`FP16`、`SmoothQuant`、`FP8`、`RTN-Mixed`、`AWQ`、`RTN`、`GPTQ`），累计 **25,496 局同初态配对记录**。
- 支持按基座模型、位宽、校准需求、显存/延迟上限与允许退化阈值（`2% / 5% / 10%`）实时筛选，以及 `排行榜` 与 `跨模型对比` 双视图切换。

![EmbodiQ Multi-Model x Multi-Benchmark Leaderboard](docs/media/v4_leaderboard.png)

### 2. 交互式 3D MuJoCo 仿真 + `2:1` 无裁切双机位视频 + 逐步 `Rollout` 动作检查器
- 内置离线 Three.js WebGL 视窗，加载真实 MuJoCo 机械臂（Franka Emika Panda）与桌面场景网格及贴图，支持 **360° 鼠标拖拽旋转、滚轮缩放与多视角预设（自由 / 正视 / 侧视 / 俯视）**。
- 在 `#replay` 回放页中，将 3D 交互场景、原生 **`2:1` (`512×256`) 无裁切双机位视频**（左：全局相机 `Agent View`，右：腕部相机 `Wrist View`）、**可拖拽 Step 进度条**与右侧 **`动作序列 (Rollout)`**（逐步展示每块推理耗时、位移增量 `Δxyz`、姿态增量 `Δrpy`、夹爪 `OPEN/CLOSE` 及执行后末端位姿）完全联动。

![EmbodiQ 3D Replay, Dual-Camera Video & Step-by-Step Rollout Inspector](docs/media/v4_replay_rollout.png)

### 3. 方法详情页、选层消融与 `keep_bf16.json` 配方工作台
- 每个方案详情页提供完整 `模型 · 量化方案（评测基准）` 上下文、「一格一局」配对成败矩阵、4 项自动化评测诊断摘要，以及 **`RTN-Mixed` 跨层交互选层 vs 单层孤立选层对照**与可交互调参的 BF16 保留层配方导出器。

![EmbodiQ Method Detail & Mixed-Precision Layer Selection Workbench](docs/media/v4_method_ablation.png)

---

## 已内置实测结果摘要

### 1. `LIBERO` 四套件配对评测（`Spatial / Object / Goal / Long`，每套件 `n = 500`，单配置共 `2,000` 局，NVIDIA L40）

| 基座模型 | 量化方案 | 四套件均值 | Spatial | Object | Goal | Long | 稳态显存 (GiB) | 单动作耗时 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **VLA-Adapter** | `FP16` | **97.60%** | 98.0% | 99.4% | 97.6% | 95.4% | 9.29 | 6.43 |
| **VLA-Adapter** | `RTN-Mixed` (W4+2% BF16) | **97.15%** | 98.6% | 99.0% | 97.4% | 93.6% | 7.73 | 10.50 |
| **VLA-Adapter** | `AWQ` (W4G128) | **97.10%** | 98.0% | 98.8% | 95.6% | 96.0% | 6.52 | 10.81 |
| **VLA-Adapter** | `RTN` (W4G128) | 93.85% | 98.6% | 95.2% | 87.8% | 93.8% | 6.55 | 10.54 |
| **FastWAM** | `FP16` | **96.75%** | 97.0% | 99.2% | 97.4% | 93.4% | 24.06 | 68.50 |
| **FastWAM** | `RTN` (W4G128) | **96.85%** | 96.6% | 99.4% | 97.0% | 94.4% | 16.88 | 46.04 |
| **FastWAM** | `RTN-Mixed` (W4+2% BF16) | 96.35% | 96.6% | 99.0% | 97.2% | 92.6% | 16.97 | 47.58 |
| **FastWAM** | `AWQ` (W4G128) | 95.85% | 96.2% | 98.8% | 97.0% | 91.4% | 17.04 | 45.59 |
| **OpenVLA-7B** | `FP16` | 76.95% | 88.2% | 89.2% | 78.2% | 52.2% | 15.09 | 301.08 |
| **OpenVLA-7B** | `AWQ` (W4G128) | **77.80%** | 87.6% | 88.6% | 77.4% | 57.6% | 6.85 | 381.92 |
| **OpenVLA-7B** | `RTN-Mixed` (W4+2% BF16) | 75.50% | 84.0% | 87.4% | 74.2% | 56.4% | 6.90 | 375.07 |
| **OpenVLA-7B** | `RTN` (W4G128) | 74.05% | 82.6% | 87.8% | 75.6% | 50.2% | 6.74 | 364.10 |

### 2. `VLA-Adapter` 全方法扩展评测（`LIBERO-Long` `n = 100` & `LIBERO-Plus` 六类扰动 `n = 72`）

| 量化方案 | 位宽 / 校准 | LIBERO-Long (`n=100`) | Long 退化 `n10` | LIBERO-Plus (`n=72`) | Plus 退化 `n10` |
|---|---|---:|---:|---:|---:|
| `FP16` | 16-bit / 无需校准 | 95.0% | — | 58.3% | — |
| `SmoothQuant` | W8A8 / 512 帧校准+死通道保护 | **98.0%** | 1 / 95 | **63.9%** | 3 / 42 |
| `FP8` | E4M3 / 无需校准 | 97.0% | 1 / 95 | 55.6% | 7 / 42 |
| `RTN-Mixed` (交互选层 5%) | W4+5% BF16 / 无需校准 | 93.0% | 3 / 95 | **59.7%** | 4 / 42 |
| `AWQ` | W4G128 / 512 帧校准 | 93.0% | 5 / 95 | 51.4% | 8 / 42 |
| `RTN` | W4G128 / 无需校准 | 91.0% | 5 / 95 | 54.2% | 5 / 42 |
| `GPTQ` | W4G128 / 512 帧校准 | 90.0% | 6 / 95 | 55.6% | 6 / 42 |

---

## 快速开始

### 1. 在线浏览 / 本地离线预览（无需 GPU）

- 直接访问线上静态版：[https://kismeu.github.io/EmbodiQ/](https://kismeu.github.io/EmbodiQ/)
- 或在本地静态预览 `demo/`：

```bash
git clone https://github.com/Kismeu/EmbodiQ.git
cd EmbodiQ
python3 -m http.server 8000 --bind 127.0.0.1 --directory demo
# 浏览器打开 http://127.0.0.1:8000/
```

### 2. 安装并启动完整本地工作台（含多卡评测与诊断 CLI）

```bash
pip install -e '.[ctl]'

# 环境与算子体检
embodiq doctor --family adapter

# 启动本地 Web 工作台（默认监听 127.0.0.1:8765）
embodiq web --port 8765
```

### 3. 命令行核心流程

```bash
# 1) 运行配对闭环评测（支持加载混合精度配方 keep_bf16.json）
embodiq evaluate --model vla_adapter --suite libero_10 --trials 10 --seed 42 \
  --quant rtn --keep-bf16 results/vla_adapter_long_keep_fine.json --out results/my_run

# 2) 逐局配对对比（输出 n11/n10/n01/n00、ΔSR 95% CI、McNemar p-value）
embodiq compare results/fp16_run results/my_run

# 3) 单帧 batch=1 真实算子延迟与显存基准测试
embodiq bench-kernel --checkpoint /path/to/checkpoint --iters 40

# 4) 重新生成静态快照 demo/demo-data.js
python3 tools/build_demo_data.py
```

---

## 扩展新模型、量化方案与基准

- **零安装提交结果**：在网页「提交结果」页（`#assets`）直接下载 `closed_loop_v1` 模板，拖入 JSON/JSONL 即可在浏览器本地完成逐局配对校验与上榜预览（支持 `LIBERO`、`LIBERO-Plus`、`SIMPLER`、`CALVIN` 及任意自定义基准）。
- **代码插件接入**：支持通过装饰器注册自定义量化回调与统一 `Policy` 接口，详见 [docs/extending.md](docs/extending.md) 与 [docs/web_workbench.md](docs/web_workbench.md)。

## 致谢

感谢 OpenVLA、VLA-Adapter、FastWAM、LIBERO 与 LIBERO-Plus 提供的开源模型与仿真环境，第三方组件说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
