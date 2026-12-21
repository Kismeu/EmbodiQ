# VLA-Adapter 真实内核延迟与显存对比（batch=1, A800-SXM4-80GB）

- 硬件：`NVIDIA A800-SXM4-80GB`，PyTorch `2.2.0+cu121`，Triton `2.2.0`，warmup=10，timed=40 queries

| 配置 | P50 (ms) | P95 (ms) | 相对 FP16 加速 | 权重+Buffer (MiB) | 压缩比 | 峰值显存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 83.97 | 87.56 | 1.00× | 2998.2 | 1.00× | 3629.3 |
| rtn_tinygemm | 115.27 | 116.72 | 0.73× | 1257.5 | 2.38× | 3300.4 |
| rtn_triton | 116.32 | 121.93 | 0.72× | 1257.5 | 2.38× | 3748.9 |
| smoothquant_int8 | 220.38 | 223.44 | 0.38× | 1777.8 | 1.69× | 2418.3 |
| fp8_e4m3fn | 211.11 | 213.39 | 0.40× | 1774.6 | 1.69× | 3153.0 |

> 注：A800（Ampere）无原生 FP8 Tensor Core，`fp8_e4m3fn` 回退至 FP16 GEMM；`smoothquant_int8` 使用真实 `torch._int_mm` INT8 计算并获得最低峰值显存（2,418.3 MiB，-33.4%），但受 `m<=16` padding 与动态量化开销影响更慢；`tinygemm` 与融合 `triton` W4 均缩减权重 2.38×，但在 `batch=1` 下反量化开销使其仍慢于 BF16 基线。
