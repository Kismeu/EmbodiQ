# VLA-Adapter LIBERO-Long-Pro 逐层选层与真实闭环 Rollout 量程溢出

- 权重格式：OpenVLA/Prismatic（官方 VLA-Adapter loader）
- 选层目标：语言主干动作 token hidden states，视觉候选层用于闭环量程漂移
- 活跃候选层数：168（357,826,560 参数），5% 保留预算 = 17,891,328 参数
- 选层总耗时：33.67s
- Isolated Top-5%：21 层（16,515,072 参数）
- Fine + Interaction Top-5%：20 层（16,400,384 参数）

## RTN 闭环 Rollout 相对 FP16 校准量程的 Top-10 溢出层

| 层 | max_ratio | clip_rate |
|---|---:|---:|
| language_model.model.layers.10.mlp.down_proj | 1.5676x | 0.000862% |
| language_model.model.layers.13.mlp.gate_proj | 1.2423x | 0.000079% |
| language_model.model.layers.7.self_attn.o_proj | 1.2206x | 0.000505% |
| language_model.model.layers.0.mlp.gate_proj | 1.2125x | 0.000033% |
| language_model.model.layers.11.mlp.down_proj | 1.1933x | 0.000253% |
| language_model.model.layers.17.self_attn.o_proj | 1.1867x | 0.000089% |
| language_model.model.layers.10.mlp.up_proj | 1.1824x | 0.000038% |
| language_model.model.layers.5.self_attn.o_proj | 1.1558x | 0.002585% |
| language_model.model.layers.10.mlp.gate_proj | 1.1521x | 0.000140% |
| language_model.model.layers.23.self_attn.k_proj | 1.1414x | 0.007280% |
