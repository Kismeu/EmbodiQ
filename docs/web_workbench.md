# 中文评测工作台

通过同一个网页选择模型、量化方法和 LIBERO 任务集合，完成正式评测、进度管理与结果对比。当前支持 OpenVLA、VLA-Adapter、FastWAM 的原始精度及 RTN；AWQ、HSA 保留为不可选的待接入项。

## 启动

完成[安装与配置](getting_started.md)后，在仓库根目录运行：

```bash
embodiq web --config configs/stage_fp16_rtn.json --runs-root results/platform --port 8765
```

打开 `http://127.0.0.1:8765`。服务默认仅监听本机，控制器独立于网页进程；关闭浏览器或重启 HTTP 服务不会自动结束已提交任务。

## 让其他人通过公网运行评测

在运行模型的机器上安装 [cloudflared](https://developers.cloudflare.com/tunnel/downloads/)，然后在项目根目录执行：

```bash
embodiq share --config configs/stage_fp16_rtn.json --runs-root results/platform --port 8770
```

命令会启动真实工作台并打印 HTTPS 地址。将地址分享给访客，登录账号为 `embodiq`；访问口令首次启动时自动生成，在本机查看：

```bash
cat results/share/access-password.txt
```

访客登录后可以从头配置并提交评测，任务在这台机器上执行，进度、日志和结果均实时读取。所有持有口令的访客共用同一个工作台，可以管理其中的任务。口令不放在网址里。

需要免登录访问时，在启动命令中加入 `--no-password`：

```bash
embodiq share --config configs/stage_fp16_rtn.json --runs-root results/platform --port 8770 --no-password
```

此时拿到链接的人可以直接查看、提交、停止或恢复评测，任务会实际使用服务器显卡。

共享期间保持机器联网、服务运行。前台运行时按 `Ctrl+C` 关闭公网入口；关闭入口不会自动停止已经提交的评测。再次启动会生成新网址，评测记录保留，口令继续有效。需要在关闭终端后继续共享时，可使用：

```bash
mkdir -p results/share
nohup embodiq share --config configs/stage_fp16_rtn.json --runs-root results/platform --port 8770 \
  > results/share/service.log 2>&1 &
```

启动信息见 `results/share/service.log`，当前网址、服务进程号和状态见 `results/share/status.json`。向其中的服务进程发送 `SIGTERM` 可关闭后台共享。已有本地工作台使用同一结果目录时，先退出旧网页服务，再启动共享服务。

可用 `--cloudflared /path/to/cloudflared` 指定隧道程序，`--password-file /path/to/password.txt` 指定访问口令文件（权限为 `600`，至少 16 个非空白字符）。临时隧道适合演示和试用，固定域名及长期运行可使用 Cloudflare 命名隧道另行部署。

## 使用流程

### 上传自己的模型与权重

打开左侧“模型与文件”：

1. 填写名称，选择“模型权重 / CKPT”、模型架构和权重适用的任务集合。
2. OpenVLA / VLA-Adapter 选择完整权重目录，包括 safetensors 主权重、配置、分词器及归一化文件。VLA-Adapter 还需要动作头和状态投影权重。FastWAM 选择一个 CKPT 和对应的 `dataset_stats.json` 文件。
3. 点击“上传并检查”。支持分片上传与暂停；中断后在同一浏览器重新选择未修改的同一批文件、保留原表单信息，再次上传即可继续。
4. 状态为“可选用”后，点击“用于评测”，对应模型、任务集合与权重会自动带入“新建评测”。核对量化方法和显卡后，再点击“开始评测”。也可展开“权重来源”手动选择；未替换的组合仍使用服务器默认权重。

文件检查只验证目录结构和必要配置，不验证权重张量形状或任务表现。真正执行时仍检查运行环境并加载模型；上传的权重沿用已有模型的输入、动作和 RTN 量化适配，不能用不同架构的权重替代。

新模型或量化方法可以选择“新模型代码 / 量化方法代码”上传目录、脚本或压缩包，状态为“待适配”。平台仅保存，不自动解压、安装依赖或执行上传代码。新模型需对接 [`Policy`](../src/embodiq/core/types.py) 的加载、重置、观测和动作输出接口；新量化方法需接入[量化回调](../src/embodiq/quant/api.py)，明确校准输入及量化范围，再通过任务验证。上传本身不会启用 AWQ、HSA 或新增可运行架构。

文件存放在运行目录同级的 `uploads/`，不进入 Git 仓库；每个上传批次独立保存，不覆盖已有文件。未完成、待补齐或待适配的文件可以删除；已可选用的权重保留，避免破坏已有实验。运行计划记录所选权重及上传校验值，继续评测不会重新切换权重来源。上传权重运行时强制使用 PyTorch 权重模式加载，不自动回退到不受限的反序列化。

默认上传空间总上限为 100 GiB。需要调整时，在启动工作台前设置 `EMBODIQ_UPLOAD_LIMIT_GIB`。免登录共享时，访客共用文件库和额度，请仅向可信使用者分享可执行评测的地址。

### 配置与运行

1. **新建评测**：选择模型、量化方法和任务集合，从下拉菜单选择显卡，填写忙碌时等待秒数。显卡编号自动读取，可点击“刷新列表”重新检测。“当前显存”显示所选显卡的剩余、已用和总显存，每 3 秒刷新，也可手动刷新。
2. **核对规模**：每个“模型 × 方法 × 任务集合”包含 10 项任务、每项 50 回合，共 500 回合。默认选择三模型、两方法及四集合，共 31 个阶段、12,000 回合。
3. **任务管理**：查看状态和日志；停止后可以恢复，已通过校验的完成阶段不会重复运行。
4. **评测结果**：选择已完成实验并读取结果。在“任务成功率”查看成功率对比，在“速度与显存”查看资源变化，在“性能与资源权衡”同时比较成功率与显存或单次推理耗时。图表和中文结论随任务集合筛选更新，支持报告、数据表与 SVG 图表下载。

5. **回合回看**：新建评测时在“诊断录制”中选择“仅失败回合”或“全部回合”。评测完成后，在“回合回看”按模型、方法、任务集合与结果筛选回合，播放视频并逐步查看 7 个动作维度。若原始精度在同一初始状态也有录制，两段视频并排同步播放，动作曲线叠加对照（实线为所选方法，虚线为原始精度），竖向虚线标记夹爪开合切换。
6. **差分测试**：在“回合回看”的“运行差分测试”中选择量化方法与任务集合、空闲显卡和搜索方式后开始分析。进度、日志与停止按钮在下方任务表中；已分析的回合实时出现在“差分测试汇总”和列表的“差分结论”列。回合详情中，红色阴影为不可逆点，黄色阴影为暂时不可挽回区间，录制了接管分支时另有第三段视频。命令行等价于 `embodiq rescue`。

权衡图中，空心灰点为原始精度，蓝点为 RTN，箭头表示量化前后的变化。悬停或用键盘聚焦数据点可查看数值；左上方表示成功率更高、资源占用更低。单次推理耗时用于同一模型内部比较。

页面中的成功率变化显示为 `%`，计算方式为 RTN 成功率减去原始成功率（例如 90% → 87% 显示 −3%）；显存和耗时显示相对原始精度的变化比例。缺少配对结果时不生成变化结论。

首次打开时选中检测到的第一张显卡，请根据显存和机器使用情况调整。未检测到显卡或读取失败时，页面提示刷新列表，不能提交评测。显卡忙碌时任务等待或阻塞，不会终止其他实验。FastWAM 固定使用首帧模式。未满足正式评测协议的旧记录不在当前列表展示；原始文件保留在本地。

显存区域只读取容量信息，不展示型号、驱动版本或设备标识。读取失败时显示提示，不以零占用代替；只读演示不提供实时显存。显存读数不代表显卡已空闲，提交时仍会检查是否有其他任务运行。

界面提供“新建评测 / 任务管理 / 评测结果 / 回合回看 / 模型与文件”五个页面。运行编号、原始日志和技术限制可展开查看；图表使用毫秒与 GiB。汇总显存为所选集合峰值的最大值，单次推理耗时为各集合平均值的均值。

## API

`GET /api/capabilities` 返回模型、方法、任务集合及当前会话令牌。变更请求需携带 `X-Embodiq-Token`，服务同时校验 Host 与 Origin。

| 请求 | 用途 |
|---|---|
| `GET /api/capabilities` | 查询可用能力与会话令牌 |
| `GET /api/gpu-memory?gpu=0` | 读取所选显卡的总、已用及剩余显存（GiB） |
| `GET /api/gpus` | 读取服务器显卡编号列表 |
| `GET /api/assets` | 列出上传文件及可用状态 |
| `POST /api/assets` | 创建上传记录，提交名称、用途、架构、集合及文件路径/大小清单 |
| `GET /api/assets/{id}` | 查询文件已接收字节数，用于继续上传 |
| `POST /api/assets/{id}/files/{index}?offset={字节数}` | 上传不超过 4 MiB 的二进制分片，类型为 `application/octet-stream` |
| `POST /api/assets/{id}/complete` | 检查文件、计算 SHA-256 并封存 |
| `POST /api/assets/{id}/cancel` | 取消或删除尚未可选用的文件，释放空间 |
| `POST /api/preview` | 预览规模，不创建任务 |
| `GET /api/runs` | 列出正式评测记录 |
| `POST /api/runs` | 创建并启动评测 |
| `GET /api/runs/{id}` | 查看运行状态 |
| `GET /api/runs/{id}/logs?stage={阶段编号}` | 查看整体或分阶段日志 |
| `POST /api/runs/{id}/cancel` | 停止评测 |
| `POST /api/runs/{id}/resume` | 恢复评测 |
| `POST /api/runs/{id}/rename` | 修改评测名称：`{"name": "…"}`（最多 60 字，空字符串恢复自动命名） |
| `POST /api/runs/{id}/delete` | 删除评测：`{"confirm": "<运行编号>"}`；运行中或失败归因进行中时拒绝；目录移到评测根目录下的 `.trash/` |
| `GET /api/runs/{id}/report` | 读取通过完整性检查的报告 |
| `GET /api/runs/{id}/report/{文件名}` | 下载 Markdown、CSV、PNG 或 SVG |
| `GET /api/runs/{id}/episodes?model=&method=&suite=&status=&recorded=1` | 列出回合，`status=failed` 表示所有未成功回合 |
| `GET /api/runs/{id}/episodes/{模型}/{方法}/{集合}/{任务}/{回合}` | 读取录制轨迹摘要（动作、夹爪切换、单次推理耗时） |
| `GET /api/runs/{id}/episodes/{模型}/{方法}/{集合}/{任务}/{回合}/video` | 播放录制视频，支持 HTTP Range |
| `GET /api/runs/{id}/episodes/{模型}/{方法}/{集合}/{任务}/{回合}/takeover-video` | 播放原始精度在不可逆点前接管的分支视频 |
| `GET /api/runs/{id}/rescue-summary` | 按模型 × 方法 × 集合汇总差分测试结论 |
| `POST /api/runs/{id}/rescue` | 启动差分测试：`model`、`method`、`suite`、`gpu`，可选 `mode`（`backward`/`scan`）与 `record_branch`；仅限已完成且开启录制的实验，显卡需空闲 |
| `GET /api/runs/{id}/rescue-jobs` | 差分测试任务状态：正在分析、已完成、运行失败、已停止、运行中断 |
| `GET /api/runs/{id}/rescue-jobs/{键}/log` | 查看差分测试日志，键为 `模型.方法.集合` |
| `POST /api/runs/{id}/rescue-jobs/{键}/cancel` | 停止差分测试 |

预览或提交请求示例：

```json
{
  "models": ["vla_adapter"],
  "methods": ["fp16", "rtn"],
  "suites": ["libero_spatial"],
  "profile": "formal",
  "gpu": 0,
  "wait_seconds": 0
}
```

`profile` 可省略，固定使用 `formal`。可选 `"name"` 为评测命名。预览返回 `estimated_seconds`（按以往每回合耗时粗略估计）与 `large`（超过 2,000 回合或 2 小时），页面据此在提交前确认。可选 `"record": "off" | "failures" | "all"` 开启诊断录制，默认 `off`。录制文件被修改后，回看接口会拒绝读取。上述请求为 1,000 回合、5 个阶段。恢复请求仅允许指定 `gpu` 与 `wait_seconds`。

预览和提交时可加 `"weights": {"openvla": {"libero_spatial": "上传记录ID"}}`，按模型和任务集合替换默认权重。仅接受文件检查通过、模型架构及适用集合均匹配的权重。

报告需运行完成，且计划和各阶段产物的哈希保持一致；不完整或被修改的报告会被拒绝。只有四集合全部完成，才给出四集合平均成功率。单次推理耗时不等于机器人端到端动作时延，运行与加载峰值显存分别报告。

## 只读演示

`demo/` 使用相同界面，支持本地离线预览与报告下载，不允许提交或修改任务。当前快照来自通过准入检查的正式实验历史矩阵，共 24 个组合、12,000 回合。

从配置页选择模型、方法和任务集合，点击“查看本配置示例”，进入对应的任务摘要；再点击“下一步：对比结果”，查看同一配置的结果。历史汇总没有托管运行的逐阶段进度，演示以任务评测、资源测量和报告摘要说明范围，不构造执行日志。报告保留历史资源采样频率和权重身份记录的限制。当前控制器的完整性校验与历史数据可追溯程度不能混为一谈。

## 开发验证

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python -m pytest -q tests/test_web.py tests/test_pipeline.py
```

这些测试使用 CPU 模型替身验证 HTTP、控制器生命周期、正式报告准入、停止与恢复、独占锁及篡改拒绝，不生成真实模型的性能结论。

界面信息组织参考 RLark 与 Genie Sim / RoboColiseum，关联范围见[第三方说明](../THIRD_PARTY.md)。
