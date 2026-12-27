# EmbodiQ Web 工作台使用说明（v4）

EmbodiQ Web 工作台提供统一的可视化评测、逐局配对诊断、3D MuJoCo 仿真回放、混合精度选层配方构建与多卡任务调度能力，同时支持导出完全独立的纯静态快照（`demo/`）托管于 GitHub Pages。

## 启动方式

### 1. 完整本地工作台（含多卡评测）

在仓库根目录执行：

```bash
embodiq web --port 8765
```

浏览器打开 `http://127.0.0.1:8765/`。服务默认监听 `127.0.0.1`，所有写操作均受 `X-Embodiq-Token`、Host/Origin 校验与严格 `Content-Security-Policy: default-src 'self'` 保护。

### 2. 公网临时共享

如需让协作者通过公网查看或提交评测，可使用 `cloudflared` 隧道：

```bash
embodiq share --port 8770
```

访问口令默认生成于 `results/share/access-password.txt`（如需免登录可加 `--no-password`，请仅向可信使用者分享）。

### 3. 纯静态只读站点（GitHub Pages / `demo/`）

`demo/` 与在线站点共用同一套 `app.js` 和 `style.css`，通过 `demo-data.js` 与 `demo.js` 在浏览器端拦截 `/api/*` 只读查询，并直接加载 `./replays3d/*`（Three.js 3D 场景与动作块）和 `./videos/*.mp4`（`2:1` 双机位视频）。每次新增实验报告后运行：

```bash
python3 tools/build_demo_data.py
```

即可刷新静态数据快照。

---

## 页面结构

1. **评测榜单（`#leaderboard`）**
   - **顶部交互式 3D 对比样例**：基于离线 `three.min.js` 渲染真实 MuJoCo Franka Emika Panda 机械臂与桌面任务场景，支持 360° 拖拽旋转、滚轮缩放、多视角预设、进度条拖动以及同初态下 `FP16` 与 `RTN (W4)` 方案即时切换。
   - **多基准 × 多模型榜单**：提供 `LIBERO`（`Spatial / Object / Goal / Long` 四套件）、`LIBERO-Plus`、`SIMPLER` 与 `CALVIN` 四个基准页签，支持按基座模型、位宽、校准方式、显存/延迟上限与退化容忍阈值筛选，并提供 `排行榜` 与 `跨模型对比` 双视图。
   - **深度分析模块**：包含任意两方案逐局对照（`#h2h-section`）、成本—成功率 Pareto 前沿图（`#pareto-section`）、分任务/扰动退化点图（`#fragility-section`）及单帧算子延迟实测（`#kernel-section`）。

2. **方案详情与选层配方（`#method`）**
   - 展示完整的 `基座模型 · 量化方案（评测基准）` 标题与配对指标。
   - **一格一局成败矩阵**：点击任意方格直达该回合的 3D 与视频回放。
   - **逐层敏感度与配方工作台**：对比「单层孤立选层」与「跨层交互选层」，支持交互式调整 BF16 保护比例并导出 `keep_bf16.json`。

3. **单局 3D + 双机位视频 + Rollout 回放（`#replay`）**
   - 左侧集成 3D MuJoCo 交互视窗、原生 `2:1`（`512×256`）无裁切双机位视频（全局机位 + 腕部机位）与统一 Step 进度条。
   - 右侧提供逐步 `动作序列 (Rollout)` 检查器（展示初始位姿与每个动作块的耗时、`Δxyz`、`Δrpy`、夹爪状态及执行后位姿），点击任意 Turn 即可同步定位 3D 与视频帧。

4. **运行记录（`#runs`）与新建评测抽屉（`#create`）**
   - 可视化展示服务器全部 GPU 与显存占用，支持多卡并行调度、停止/恢复任务及查看逐阶段日志。

5. **提交结果与插件扩展（`#assets`）**
   - 免安装拖拽 `closed_loop_v1` JSON / JSONL 并在浏览器内实时校验配对完整性与预览榜单；本地工作台模式下支持扫描服务器权重目录、分片上传权重及管理量化/模型插件。

---

## 核心 HTTP 接口

| 端点 | 说明 |
|---|---|
| `GET /api/capabilities` | 查询可用模型、量化方法、任务集及 CSRF 会话令牌 |
| `GET /api/leaderboard` | 聚合全量配对榜单与 `suite_catalog`（支持多维过滤参数） |
| `GET /api/reports/{id}` | 获取单份报告的逐局明细、选层数据与视频清单 |
| `GET /api/reports/{id}/compare?a=&b=` | 计算同一报告内任意两方案的精确四象限（`n11/n10/n01/n00`）对照 |
| `GET /api/doctor?report={id}` | 获取 4 项自动化评测诊断结论 |
| `GET/POST /api/recipes` | 读取或保存 `keep_bf16.json` 混合精度配方 |
| `GET/POST /api/runs` | 查询或创建多卡闭环评测任务 |
| `GET /api/gpus` / `GET /api/gpu-memory?gpu=0` | 只读查询服务器可用 GPU 及实时显存 |
| `GET /replays3d/{file}` / `GET /videos/{file}` | 静态分发 3D 场景网格、纹理、动作块及支持 Range 的双机位视频 |
