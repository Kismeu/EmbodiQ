# VLA-Adapter LIBERO-Long (libero_10) 八组多方法逐局配对闭环榜单（320 回合）

- 模型：`LIBERO-Long-Pro`，协议：`official.vla_adapter`，任务：`tasks 0..9 × 4 trials = 40 episodes / 组`，随机种子：`42`
- 共享校准集：`results/vla_adapter_long_calib.pt`（GPTQ / SmoothQuant / FP8 共用同一份 596 层确定性激活）

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | p-value | 平均步数 | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---:|---|
| FP16 基线 | 97.50% (39/40) | — | — | — | 256.7 | 3036.9 | 100.0 | BASE |
| FP8 (E4M3FN) | 97.50% (39/40) | +0.00 | 39 / 0 / 0 / 1 | 1 | 255.0 | 1807.8 | 241.4 | VALID / PASS |
| RTN + Fine+Interaction (21 层) | 97.50% (39/40) | +0.00 | 39 / 0 / 0 / 1 | 1 | 261.3 | 1320.0 | 131.8 | VALID / PASS |
| Uniform RTN W4 | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 273.4 | 1299.9 | 127.9 | VALID / FAIL |
| RTN + Isolated Top-5% (24 层) | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 268.9 | 1335.5 | 132.2 | VALID / FAIL |
| GPTQ W4G128 | 95.00% (38/40) | -2.50 | 38 / 1 / 0 / 1 | 1 | 282.8 | 1314.9 | 127.6 | VALID / FAIL |
| SmoothQuant W8A8 | 10.00% (4/40) | -87.50 | 4 / 35 / 0 / 1 | 5.821e-11 | 497.4 | 1822.6 | 243.2 | VALID / FAIL |
| SmoothQuant + RTN-Fine (20 层) | 5.00% (2/40) | -92.50 | 2 / 37 / 0 / 1 | 1.455e-11 | 508.5 | 1838.7 | 236.1 | VALID / FAIL |
