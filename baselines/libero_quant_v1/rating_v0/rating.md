# Deployment rating (embodiq-rating/v0)

Baseline `libero_quant_v1` · hardware profile `nvidia-l40-48gb` · robustness: vla_adapter on `liberoplus_subset_v1_k6`

| Model | Config | Reliability | Robustness | Efficiency | Overall | Deployable |
|---|---|---|---|---|---|---|
| fastwam | FP16 | ★★★★★<br>96.8% | –<br>not measured | ★★☆☆☆<br>68.5 ms/action, 24.1 GiB | ★★★☆☆ (provisional) | yes |
| fastwam | RTN W4 | ★★★★★<br>96.8%, Δ +0.1 [-0.7, +0.9] | –<br>not measured | ★★★☆☆<br>46.0 ms/action, 16.9 GiB | ★★★★☆ (provisional) | yes |
| fastwam | RTN W4 + sensitive bf16 (0.02) | ★★★★★<br>96.4%, Δ -0.4 [-1.2, +0.4] | –<br>not measured | ★★★☆☆<br>47.6 ms/action, 17.0 GiB | ★★★★☆ (provisional) | yes |
| fastwam | AWQ W4 | ★★★★★<br>95.8%, Δ -0.9 [-1.8, -0.0] (boundary) | –<br>not measured | ★★★☆☆<br>45.6 ms/action, 17.0 GiB | ★★★★☆ (provisional) | yes |
| openvla | FP16 | ★★☆☆☆<br>77.0% | –<br>not measured | ★★☆☆☆<br>301.1 ms/action, 15.1 GiB | ★★☆☆☆ (provisional) | no: reliability below 3 stars |
| openvla | RTN W4 | ★★☆☆☆<br>74.1%, Δ -2.9 [-5.2, -0.6] | –<br>not measured | ★★★☆☆<br>364.1 ms/action, 6.7 GiB | ★★☆☆☆ (provisional) | no: reliability below 3 stars; not non-inferior to FP16 |
| openvla | RTN W4 + sensitive bf16 (0.02) | ★★☆☆☆<br>75.5%, Δ -1.4 [-3.7, +0.8] | –<br>not measured | ★★★☆☆<br>375.1 ms/action, 6.9 GiB | ★★☆☆☆ (provisional) | no: reliability below 3 stars; not non-inferior to FP16 |
| openvla | AWQ W4 | ★★☆☆☆<br>77.8%, Δ +0.9 [-1.3, +3.0] | –<br>not measured | ★★★☆☆<br>381.9 ms/action, 6.8 GiB | ★★☆☆☆ (provisional) | no: reliability below 3 stars |
| vla_adapter | FP16 | ★★★★★<br>97.6% | ★★★☆☆<br>SRS 0.644, weakest: Robot Initial States | ★★★★☆<br>6.4 ms/action, 9.3 GiB | ★★★★☆ | yes |
| vla_adapter | RTN W4 | ★★★☆☆<br>93.8%, Δ -3.8 [-4.9, -2.6] | ★☆☆☆☆<br>SRS 0.587, weakest: Robot Initial States | ★★★★☆<br>10.5 ms/action, 6.6 GiB | ★★☆☆☆ | no: not non-inferior to FP16 |
| vla_adapter | RTN W4 + sensitive bf16 (0.02) | ★★★★★<br>97.2%, Δ -0.4 [-1.3, +0.4] | ★★★☆☆<br>SRS 0.610, weakest: Robot Initial States | ★★★★☆<br>10.5 ms/action, 7.7 GiB | ★★★★☆ | yes |
| vla_adapter | AWQ W4 | ★★★★★<br>97.1%, Δ -0.5 [-1.4, +0.4] | ★★★☆☆<br>SRS 0.613, weakest: Robot Initial States | ★★★★☆<br>10.8 ms/action, 6.5 GiB | ★★★★☆ | yes |

## Rules

- Reliability: four-suite mean success ≥ 95.0 / 90.0 / 80.0 / 65.0% for 5 / 4 / 3 / 2 stars. Compressed entries must be non-inferior to FP16 (paired 95% lower bound > −3.0 pts), else at most 3 stars.
- Robustness: scene robustness score ≥ 0.8 / 0.7 / 0.6 / 0.5; one star less when ΔSRS vs FP16 is entirely below −0.025.
- Efficiency (nvidia-l40-48gb): mean of latency stars (≤ 10.0 / 20.0 / 50.0 / 100.0 ms per action) and memory stars (≤ 4.0 / 8.0 / 16.0 / 24.0 GiB).
- Overall: weighted {'reliability': 0.5, 'robustness': 0.3, 'efficiency': 0.2}, at most the weakest rated dimension + 1; provisional when a dimension is not measured.
- Deployable: reliability ≥ 3 stars and, for compressed entries, non-inferior to FP16.
