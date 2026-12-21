# VLA-Adapter LIBERO-Spatial 2x2 真实闭环垂直切片

- 模型：VLA-Adapter/LIBERO-Spatial-Pro（LIBERO-Spatial tasks 0-4 x 4 trials = 20 配对局/格，共 80 局真实 MuJoCo 3.3.2 EGL 闭环，seed=42）
- 量化：RTN W4G128（568 INT4 + 28 INT8，真实存储 2,800 MiB -> 1,060 MiB，整模型压缩 2.64x）
- 延迟条件：blocking 100 ms（20 Hz 下等效 2 个控制步）

## 2x2 闭环矩阵

| 格位 | 条件 | 成功/总局 | 成功率 | 平均步数 |
|---|---|---:|---:|---:|
| fp_fp | FP16 + 无延迟 | 20/20 | 100.00% | 97.8 |
| q_fp | RTN W4 + 无延迟 | 20/20 | 100.00% | 99.2 |
| fp_q | FP16 + 100ms 延迟 | 20/20 | 100.00% | 126.0 |
| q_q | RTN W4 + 100ms 延迟 | 20/20 | 100.00% | 126.8 |

## Validator 校验与配对回归门禁

- fp_fp vs q_fp: Validator=VALID, Gate=PASS, ΔSR=+0.00%, n10=0, n01=0
- fp_fp vs fp_q: Validator=VALID, Gate=PASS, ΔSR=+0.00%, n10=0, n01=0
- fp_fp vs q_q: Validator=VALID, Gate=PASS, ΔSR=+0.00%, n10=0, n01=0

## 2x2 效应分解

- numeric_effect=+0.0000, timing_effect=+0.0000, net_effect=+0.0000, interaction=+0.0000, ranking_reversal=False
