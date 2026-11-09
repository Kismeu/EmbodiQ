# Scene robustness: vla_adapter on liberoplus_subset_v1_k6 (833 perturbed tasks)

Rates are post-stratified to the whole LIBERO-plus benchmark. Retention R = rate / clean LIBERO rate. Δ: paired difference against FP16 on the subset's tasks (unweighted, McNemar exact p).

| Category | fp16 | rtn | rtn_mixed@0.02 | awq |
|---|---|---|---|---|
| Camera Viewpoints | 45.6 (R 0.47) | 36.5 (R 0.39)<br>Δ -9.2, p=0.0034 | 41.4 (R 0.43)<br>Δ -5.0, p=0.15 | 41.6 (R 0.43)<br>Δ -2.5, p=0.55 |
| Robot Initial States | 35.0 (R 0.36) | 29.3 (R 0.31)<br>Δ -5.8, p=0.19 | 35.9 (R 0.37)<br>Δ +1.7, p=0.77 | 32.1 (R 0.33)<br>Δ -2.5, p=0.63 |
| Language Instructions | 75.0 (R 0.77) | 67.5 (R 0.72)<br>Δ -10.0, p=0.0042 | 69.5 (R 0.72)<br>Δ -7.5, p=0.035 | 70.9 (R 0.73)<br>Δ -3.3, p=0.34 |
| Light Conditions | 78.4 (R 0.80) | 66.6 (R 0.71)<br>Δ -13.1, p=0.0004 | 71.7 (R 0.74)<br>Δ -4.9, p=0.07 | 71.0 (R 0.73)<br>Δ -4.1, p=0.23 |
| Background Textures | 79.3 (R 0.81) | 76.7 (R 0.82)<br>Δ -5.3, p=0.21 | 75.3 (R 0.78)<br>Δ -2.6, p=0.55 | 79.9 (R 0.82)<br>Δ +0.9, p=1 |
| Sensor Noise | 52.1 (R 0.53) | 46.0 (R 0.49)<br>Δ -5.8, p=0.12 | 51.1 (R 0.53)<br>Δ -0.8, p=1 | 49.6 (R 0.51)<br>Δ -2.5, p=0.45 |
| Objects Layout | 74.2 (R 0.76) | 63.3 (R 0.67)<br>Δ -7.7, p=0.022 | 70.0 (R 0.72)<br>Δ -1.7, p=0.81 | 71.7 (R 0.74)<br>Δ -2.6, p=0.51 |
| **All** | 61.2 | 53.5 | 57.8 | 57.9 |
| **SRS** | 0.644 | 0.587<br>ΔSRS -0.056 [-0.083, -0.031] | 0.610<br>ΔSRS -0.033 [-0.055, -0.011] | 0.613<br>ΔSRS -0.030 [-0.051, -0.010] |
