"""Standard evaluation protocols shared by planning, reports and the web UI.

This catalog is independent of torch and of runtime plug-ins. FP16 and
RTN-Mixed are evaluation presets, not standalone linear-layer builders.
"""
from __future__ import annotations


def _method(family, label, category, precision, bits, note, *, calibrated=False,
            budget=0.0, kernel=None, exact=True, group_size=128):
    return {
        'label': label, 'short_label': label, 'family': family,
        'category': category, 'method_category': category,
        'precision': precision, 'weight_bits': bits,
        'group_size': group_size if bits == 4 else None,
        'calibration_kind': 'calibrated' if calibrated else 'none',
        'budget_bf16': budget, 'kernel_id': kernel or family, 'kernel_exact': exact,
        'is_baseline': category == 'baseline', 'protocol_note': note,
    }


# Insertion order defines the shared ordering of the catalog and coverage matrix.
STANDARD_METHODS = {
    'fp16': _method('baseline', 'FP16', 'baseline', 'FP16 / BF16', 16,
                    '原版全精度对照基线', budget=None, kernel='fp16'),
    'smoothquant': _method('smoothquant', 'SmoothQuant', 'llm_ptq', 'W8A8', 8,
                           '512 帧闭环校准 · 含极小激活通道保护', calibrated=True, kernel='smoothquant_int8'),
    'fp8': _method('fp8', 'FP8', 'llm_ptq', 'FP8 E4M3', 8,
                   '权重与激活 E4M3 浮点量化', kernel='fp8_e4m3fn'),
    'rtn_mixed': _method('rtn_mixed', 'RTN-Mixed', 'vla_native', 'W4 + 关键层 BF16', 4,
                         '跨层交互边际恢复选层混合精度', budget=0.02, kernel='rtn_tinygemm', exact=False),
    'quantvla': _method('quantvla', 'QuantVLA', 'vla_native', "W4 · CVPR'26", 4,
                        '尺度校准与输出头残差能量平衡 PTQ (CVPR 2026)', calibrated=True),
    'qvla': _method('qvla', 'QVLA', 'vla_native', "W8/4/3 · ICLR'26", 4,
                    '动作敏感度通道级混合比特分配 (ICLR 2026)', calibrated=True),
    'eaqvla': _method('eaqvla', 'EaqVLA', 'vla_native', 'W4 · EaqVLA', 4,
                      '视觉-语言-动作多模态编码对齐缩放量化 (2025)', calibrated=True),
    'quarot': _method('quarot', 'QuaRot', 'llm_ptq', 'W4A8 Hadamard', 4,
                      '块级 Hadamard 旋转抑制跨模态离群值'),
    'awq': _method('awq', 'AWQ', 'llm_ptq', 'W4G128', 4,
                   '激活显著通道缩放离线校准', calibrated=True, kernel='rtn_tinygemm', exact=False),
    'nf4': _method('nf4', 'NF4', 'industrial', 'NF4 G64', 4,
                   'QLoRA / BitsAndBytes 16 级正态浮点 4-bit', group_size=64),
    'hqq': _method('hqq', 'HQQ', 'industrial', 'W4G128 (Lp=0.7)', 4,
                   '半二次分裂无校准重尾权重优化'),
    'rtn': _method('rtn', 'RTN', 'llm_ptq', 'W4G128', 4,
                   '全候选层均匀 4-bit 舍入量化', kernel='rtn_tinygemm'),
    'gptq': _method('gptq', 'GPTQ', 'llm_ptq', 'W4G128', 4,
                    '512 帧二阶误差补偿离线校准', calibrated=True, kernel='rtn_tinygemm', exact=False),
}

# AWQ consumes a bound artifact. All other calibrated protocols use layer inputs.
ACTIVATION_METHODS = frozenset(
    mid for mid, spec in STANDARD_METHODS.items()
    if spec['calibration_kind'] == 'calibrated' and mid != 'awq'
)
