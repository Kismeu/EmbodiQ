# VLA-Adapter LIBERO-Long (libero_10) 四组逐局配对闭环对比

- 模型：`LIBERO-Long-Pro`，协议：`official.vla_adapter`，任务：`tasks 0..9 × 4 trials = 40 episodes / 组`，随机种子：`42`

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | 平均环境步数 | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---|
| FP16 基线 | 97.50% (39/40) | — | — | 256.7 | 3036.9 | 100.0 | BASE |
| Uniform RTN W4 | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 273.4 | 1299.9 | 127.9 | VALID / FAIL |
| Isolated Top-5% (24 层) | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 268.9 | 1335.5 | 132.2 | VALID / FAIL |
| Fine+Interaction Top-5% (21 层) | 97.50% (39/40) | +0.00 | 39 / 0 / 0 / 1 | 261.3 | 1320.0 | 131.8 | VALID / PASS |
