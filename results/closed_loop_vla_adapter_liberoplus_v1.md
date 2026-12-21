# VLA-Adapter LIBERO-Plus 六类扰动闭环榜单（216 回合）

- 模型：`LIBERO-Long-Pro`，基准：`LIBERO-plus`（`libero_10`，6 类扰动 × 6 任务 = 36 个扰动场景 / 组），协议：`liberoplus.v1`，随机种子：`42`
- 校准集：`results/vla_adapter_long_calib.pt`（与干净 `LIBERO-Long` 完全同一份干净任务校准激活）

## 总表（逐局配对 vs FP16）

| 配置 | 成功率 | ΔSR (pp) | n11 / n10 / n01 / n00 | p-value | 平均步数 | 权重显存 (MiB) | Query P50 (ms) | Validator / Gate |
|---|---:|---:|---|---:|---:|---:|---:|---|
| FP16 基线 | 63.89% (23/36) | — | — | — | 416.3 | 3036.9 | 99.0 | BASE |
| RTN + Fine+Interaction (21 层) | 66.67% (24/36) | +2.78 | 22 / 1 / 2 / 11 | 1 | 419.5 | 1316.7 | 131.4 | VALID / FAIL |
| Uniform RTN W4 | 61.11% (22/36) | -2.78 | 22 / 1 / 0 / 13 | 1 | 430.8 | 1299.9 | 128.7 | VALID / FAIL |
| RTN + Isolated Top-5% (24 层) | 61.11% (22/36) | -2.78 | 20 / 3 / 2 / 11 | 1 | 437.6 | 1316.9 | 128.2 | VALID / FAIL |
| FP8 (E4M3FN) | 55.56% (20/36) | -8.33 | 19 / 4 / 1 / 12 | 0.375 | 450.4 | 1807.8 | 238.8 | VALID / FAIL |
| GPTQ W4G128 | 36.11% (13/36) | -27.78 | 13 / 10 / 0 / 13 | 0.001953 | 546.7 | 1314.9 | 127.3 | VALID / FAIL |

## 按扰动类别拆解

| 扰动类别 | FP16 | RTN+Fine | Uniform RTN | RTN+Isolated | FP8 | GPTQ |
|---|---:|---:|---:|---:|---:|---:|
| Background Textures | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| Camera Viewpoints | 2/6 | 2/6 | 2/6 | 1/6 | 1/6 | 1/6 |
| Language Instructions | 5/6 | 5/6 | 5/6 | 5/6 | 4/6 | 3/6 |
| Light Conditions | 4/6 | 4/6 | 4/6 | 4/6 | 4/6 | 1/6 |
| Objects Layout | 4/6 | 5/6 | 3/6 | 4/6 | 3/6 | 1/6 |
| Robot Initial States | 2/6 | 2/6 | 2/6 | 2/6 | 2/6 | 1/6 |

## 配对 vs Uniform RTN W4

- `GPTQ` vs `Uniform RTN`: ΔSR=-25.00 pp, n10=10, n01=1, p=0.01172
- `FP8` vs `Uniform RTN`: ΔSR=-5.56 pp, n10=4, n01=2, p=0.6875
- `RTN+Fine` vs `Uniform RTN`: ΔSR=+5.56 pp, n10=1, n01=3, p=0.625
