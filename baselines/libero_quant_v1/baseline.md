# EmbodiQ LIBERO quantization baseline v1

Frozen 2026-11-09 · protocol `unified.v3` · seed 42 · 50 trials × 10 tasks per suite.

Success rate (Wilson 95% CI); Δ is paired against FP16 on the same initial states (McNemar exact p).

| Model | Method | Spatial | Object | Goal | Long | Mean | Δ vs FP16 |
|---|---|---|---|---|---|---|---|
| fastwam | FP16 | 97.0 (95.1–98.2) | 99.2 (98.0–99.7) | 97.4 (95.6–98.5) | 93.4 (90.9–95.3) | 96.8 | – |
| fastwam | RTN W4 | 96.6 (94.6–97.9)<br>Δ -0.4, p=0.82 | 99.4 (98.3–99.8)<br>Δ +0.2, p=1 | 97.0 (95.1–98.2)<br>Δ -0.4, p=0.8 | 94.4 (92.0–96.1)<br>Δ +1.0, p=0.44 | 96.8 | +0.1 |
| fastwam | RTN W4 + sensitive bf16 (0.02) | 96.6 (94.6–97.9)<br>Δ -0.4, p=0.81 | 99.0 (97.7–99.6)<br>Δ -0.2, p=1 | 97.2 (95.4–98.3)<br>Δ -0.2, p=1 | 92.6 (90.0–94.6)<br>Δ -0.8, p=0.61 | 96.4 | -0.4 |
| fastwam | AWQ W4 | 96.2 (94.1–97.6)<br>Δ -0.8, p=0.5 | 98.8 (97.4–99.4)<br>Δ -0.4, p=0.73 | 97.0 (95.1–98.2)<br>Δ -0.4, p=0.79 | 91.4 (88.6–93.6)<br>Δ -2.0, p=0.14 | 95.8 | -0.9 |
| openvla | FP16 | 88.2 (85.1–90.7) | 89.2 (86.2–91.6) | 78.2 (74.4–81.6) | 52.2 (47.8–56.5) | 77.0 | – |
| openvla | RTN W4 | 82.6 (79.0–85.7)<br>Δ -5.6, p=0.0078 | 87.8 (84.6–90.4)<br>Δ -1.4, p=0.52 | 75.6 (71.6–79.2)<br>Δ -2.6, p=0.3 | 50.2 (45.8–54.6)<br>Δ -2.0, p=0.53 | 74.1 | -2.9 |
| openvla | RTN W4 + sensitive bf16 (0.02) | 84.0 (80.5–87.0)<br>Δ -4.2, p=0.033 | 87.4 (84.2–90.0)<br>Δ -1.8, p=0.4 | 74.2 (70.2–77.8)<br>Δ -4.0, p=0.12 | 56.4 (52.0–60.7)<br>Δ +4.2, p=0.16 | 75.5 | -1.4 |
| openvla | AWQ W4 | 87.6 (84.4–90.2)<br>Δ -0.6, p=0.83 | 88.6 (85.5–91.1)<br>Δ -0.6, p=0.83 | 77.4 (73.5–80.8)<br>Δ -0.8, p=0.78 | 57.6 (53.2–61.9)<br>Δ +5.4, p=0.066 | 77.8 | +0.9 |
| vla_adapter | FP16 | 98.0 (96.4–98.9) | 99.4 (98.3–99.8) | 97.6 (95.9–98.6) | 95.4 (93.2–96.9) | 97.6 | – |
| vla_adapter | RTN W4 | 98.6 (97.1–99.3)<br>Δ +0.6, p=0.55 | 95.2 (93.0–96.8)<br>Δ -4.2, p=4.9e-05 | 87.8 (84.6–90.4)<br>Δ -9.8, p=6.8e-10 | 93.8 (91.3–95.6)<br>Δ -1.6, p=0.24 | 93.8 | -3.8 |
| vla_adapter | RTN W4 + sensitive bf16 (0.02) | 98.6 (97.1–99.3)<br>Δ +0.6, p=0.45 | 99.0 (97.7–99.6)<br>Δ -0.4, p=0.73 | 97.4 (95.6–98.5)<br>Δ -0.2, p=1 | 93.6 (91.1–95.4)<br>Δ -1.8, p=0.18 | 97.2 | -0.4 |
| vla_adapter | AWQ W4 | 98.0 (96.4–98.9)<br>Δ +0.0, p=1 | 98.8 (97.4–99.4)<br>Δ -0.6, p=0.51 | 95.6 (93.4–97.1)<br>Δ -2.0, p=0.099 | 96.0 (93.9–97.4)<br>Δ +0.6, p=0.71 | 97.1 | -0.5 |

## Notes

- All cells from one deterministic-mode run (20261106_155433_0ed45de8e1, configs/libero_quant_v1.json): reruns on the same GPU model, driver and libraries reproduce episode by episode.
- W4 = 4-bit weights, group size 128, tinygemm kernel; int8 fallback for layers the int4 kernel cannot take. VLA-Adapter runs fixed-shape blocks as CUDA graphs (bit-identical actions).
- AWQ = awq_reference_port_v2 (official llm-awq algorithm, mean|x| floored at 1% of its max).
- RTN W4 + sensitive bf16 (0.02) keeps the most sensitive layers in bf16 within 2% of the in-scope parameters, chosen per model and suite on training frames.

## Sources

| Model | Method | Suite | Run | Report sha256 |
|---|---|---|---|---|
| fastwam | fp16 | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | fp16 | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | fp16 | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | fp16 | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn_mixed@0.02 | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn_mixed@0.02 | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn_mixed@0.02 | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | rtn_mixed@0.02 | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | awq | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | awq | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | awq | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| fastwam | awq | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | fp16 | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | fp16 | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | fp16 | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | fp16 | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn_mixed@0.02 | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn_mixed@0.02 | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn_mixed@0.02 | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | rtn_mixed@0.02 | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | awq | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | awq | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | awq | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| openvla | awq | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | fp16 | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | fp16 | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | fp16 | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | fp16 | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn_mixed@0.02 | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn_mixed@0.02 | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn_mixed@0.02 | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | rtn_mixed@0.02 | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | awq | libero_10 | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | awq | libero_goal | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | awq | libero_object | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
| vla_adapter | awq | libero_spatial | `20261106_155433_0ed45de8e1` | `b9d32e461c8a` |
