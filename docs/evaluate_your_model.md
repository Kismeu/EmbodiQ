# 评测你自己的模型

EmbodiQ 负责仿真环境、测评协议、统计和报告。你的模型留在自己的环境，甚至另一台机器上，只需要启动一个"策略服务"：每次收到一帧观测，返回一段动作。通信协议与 openpi 的策略服务一致，openpi 的 `serve_policy.py` 不用修改就能接入。

## 1. 启动策略服务

**已有 openpi 服务**：直接启动即可。它接收的观测格式就是下面的 `openpi_libero`。

**其他模型**：用几行代码包装你的推理函数：

```python
import numpy as np
from embodiq.remote.server import serve

def infer(obs):
    # obs 是评测端发来的观测，格式见第 3 节
    actions = my_model.predict(obs)              # (K, 7) 动作块
    return {"actions": np.asarray(actions, np.float32)}

serve(infer, port=8000, metadata={"model_id": "my-vla", "replan_steps": 5})
```

返回要求：

- `actions` 形状为 (K, 7)：前 6 维是末端位移和转动，最后一维是夹爪（-1 张开，+1 闭合），与 LIBERO 的 `env.step` 约定相同。
- 可选 `num_valid`：这段动作中最多可执行前几个。
- 元数据里的 `replan_steps` 是每次查询后实际执行的动作数，不填时默认执行整段。

服务端依赖：`pip install msgpack websockets`。

## 2. 准备评测端环境

```bash
bash env/setup_evaluator.sh        # 建 conda 环境 embodiq_eval：LIBERO + EmbodiQ，不含任何模型代码
```

渲染使用 EGL（`MUJOCO_GL=egl`），有两种方式：

- **NVIDIA 显卡**：只占几百 MB 显存，所有正式结果都用这种方式。
- **没有可用显卡**：用 Mesa 的软件渲染设备在 CPU 上运行，一个 400 步的回合约 2 分钟。环境变量写在 `env/setup_evaluator.sh` 开头的注释里；设备序号用 `python tools/egl_devices.py` 查看。

软件渲染与显卡渲染的画面可能有极细微的差异，所以每条结果都会记录渲染方式。

## 3. 运行评测

**单个任务集合**：

```bash
python -m embodiq.entry.run_adapter --model remote --remote-uri ws://<主机>:8000 \
  --remote-format openpi_libero --remote-label fp16 \
  --protocol unified.v3 --suite libero_goal --trials 50 --seed 42 --deterministic --out results/my_model
```

**一键流程**：在配置的 `models` 里加一项远程模型，即可和内置模型放在同一次评测、同一份报告里：

```json
"my-vla": {"family": "remote", "uri": "ws://gpu-box:8000", "format": "openpi_libero",
           "replan_steps": 5, "label": "awq-w4g128"}
```

远程模型按服务端的原样评测，EmbodiQ 不会再对它做量化。服务端用的精度或压缩方式写在 `label` 里，它会作为评测条件记录下来。

观测格式（`--remote-format`）有两种：

- **`openpi_libero`**：与 openpi 官方 LIBERO 客户端完全相同，包含：
  - `observation/image`、`observation/wrist_image`：两路画面，旋转 180°，等比缩放并补边到 224；
  - `observation/state`：末端位置、轴角和夹爪开合，共 8 维；
  - `prompt`：任务指令。
- **`embodiq`**：原始画面和仿真状态，供需要自己做预处理的模型使用，包含：
  - `images`：两路原始画面，256×256，未旋转；
  - `state`：同上的 8 维状态；
  - `raw`：其余仿真状态；
  - `prompt`、`t`：任务指令和当前步数；
  - `episode`：任务编号、回合编号和种子。有内部状态的模型可以据此判断何时开始新回合。

## 4. 其他测评

- **场景鲁棒性**：使用 `configs/liberoplus_v1.json`，在冻结的 LIBERO-Plus 扰动子集（833 个任务）上评测。报告给出每类扰动下的保持率和鲁棒性总分。
- **把推理耗时放进闭环**：`--inference-delay async --latency-ms 180`。模型计算期间机器人不会停下：
  - 异步模式下继续执行上一段动作；
  - 同步模式（`blocking`）下原地等待。

  延迟可以取任意硬件上实测的推理耗时，这样就能比较"更快但略不准"和"更准但更慢"在部署时谁更好。

## 5. 结果里记录了什么

- **每次查询**：评测端测得的往返时延，以及服务端自报的纯推理时间（`server_infer_ms`）。两者之差就是网络和序列化开销。
- **每个回合**：所用初始状态的哈希、确定性模式、渲染方式。
- **服务端**：返回的元数据原样保存。

远程模型的显存和功耗由服务端自己负责，评测端无法测量。如果要进入效率评级，请在部署设备上用固定输入运行资源专测，参见 `tools/run_resource_bench.py`。
