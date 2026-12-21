# OpenVLA-7B (LIBERO-Long) 跨架构闭环三组对照（30 回合）

- 模型：`openvla/openvla-7b-finetuned-libero-10`（7B 自回归 Llama-2 VLA，原生 PyTorch 2.2 SDPA），协议：`official.openvla`，`tasks 0..4 × 2 trials = 10 eps / 组`，随机种子：`42`

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | p-value | 平均步数 | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---:|---|
| FP16 基线 | 80.0% (8/10) | — | — | — | 340.5 | 14428.7 | 217.7 | BASE |
| Uniform RTN W4 | 60.0% (6/10) | -20.00 | 5 / 3 / 1 / 1 | 0.625 | 362.4 | 5359.3 | 403.4 | VALID / FAIL |
| FP8 (E4M3FN) | 60.0% (6/10) | -20.00 | 5 / 3 / 1 / 1 | 0.625 | 392.9 | 8257.9 | 940.4 | VALID / FAIL |

> **跨架构对比**：在相同 `LIBERO-Long` 任务集上，同样使用 `Uniform RTN W4`，`VLA-Adapter`（0.5B Qwen2.5 + L1 action-chunk 回归）仅降 `-2.50 pp` 且单次查询慢 `1.28×`；而 `OpenVLA-7B`（7B 自回归逐 token 解码）下降 **`-20.00 pp`**（`8/10 → 6/10`）且单次查询慢 **`1.85×`**（`217.7 → 403.4 ms`）。
