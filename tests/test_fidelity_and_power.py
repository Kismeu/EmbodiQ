"""Fixed-input action fidelity and board-power integration."""
import os
import sys
from types import SimpleNamespace

import numpy as np

from embodiq.core.fidelity import compare_actions, headroom_verdict
from embodiq.core.memory import MemoryProbe


def test_identical_actions_are_lossless_and_split_by_suite():
    rng = np.random.default_rng(0)
    ref = {f'libero_goal__{i:02d}': rng.normal(size=(8, 7)).astype(np.float32) for i in range(4)}
    ref.update({f'libero_10__{i:02d}': rng.normal(size=(8, 7)).astype(np.float32) for i in range(3)})
    groups = {k: k.split('__')[0] for k in ref}
    s = compare_actions(ref, dict(ref), groups)
    assert s['n_inputs'] == 7 and s['n_unpaired'] == 0 and s['n_shape_mismatch'] == 0
    assert s['mean_abs_err'] == 0 and s['gripper_agreement'] == 1.0
    assert set(s['by_group']) == {'libero_goal', 'libero_10'}
    assert s['by_group']['libero_10']['n_steps'] == 24
    assert headroom_verdict('vla_adapter', s)['verdict'] == 'NO_HEADROOM'


def test_gripper_flip_and_unpaired_inputs_are_reported_not_hidden():
    a = np.ones((1, 7), dtype=np.float32)
    flipped = a.copy()
    flipped[0, 6] = -1
    s = compare_actions({'s__a': a, 's__b': a, 's__only_ref': a},
                        {'s__a': a, 's__b': flipped, 's__c': np.ones((2, 7))})
    assert s['n_inputs'] == 2 and s['n_unpaired'] == 2
    assert s['gripper_agreement'] == 0.5
    # a failed check is conclusive even though OpenVLA has no token data ...
    assert headroom_verdict('openvla', s)['verdict'] == 'HEADROOM'
    # ... but passing checks alone cannot claim lossless without it
    clean = compare_actions({'s__a': a}, {'s__a': a})
    assert headroom_verdict('openvla', clean)['verdict'] == 'INCONCLUSIVE'


def test_chunk_length_mismatch_is_excluded_and_counted():
    s = compare_actions({'s__a': np.zeros((8, 7))}, {'s__a': np.zeros((10, 7))})
    assert s['n_inputs'] == 0 and s['n_shape_mismatch'] == 1 and s['mean_abs_err'] is None


def test_power_is_integrated_between_resets(monkeypatch):
    watts = [100.0]
    api = SimpleNamespace(
        nvmlDeviceGetComputeRunningProcesses=lambda h: [SimpleNamespace(pid=os.getpid(), usedGpuMemory=1)],
        nvmlDeviceGetPowerUsage=lambda h: int(watts[0] * 1000))
    monkeypatch.setitem(sys.modules, 'pynvml', api)
    clock = [0.0]
    monkeypatch.setattr('embodiq.core.memory.time.perf_counter', lambda: clock[0])
    probe = MemoryProbe()
    probe._nvml_handle = object()
    monkeypatch.setattr(probe, '_torch', lambda: None)
    watts[0] = 500.0
    probe._sample_nvml()  # pre-reset energy must not leak into the window
    probe.reset_peak()  # sample at t=0, 500 W
    clock[0], watts[0] = 2.0, 100.0
    probe._sample_nvml()
    clock[0] = 4.0
    rep = probe.power_report()  # sample at t=4, 100 W
    assert rep['available'] and rep['n_samples'] == 3
    assert rep['energy_j'] == 0.5 * (500 + 100) * 2 + 100 * 2
    assert rep['duration_s'] == 4.0 and rep['peak_w'] == 500.0


def test_power_unavailable_without_nvml(monkeypatch):
    probe = MemoryProbe()
    monkeypatch.setattr(probe, '_torch', lambda: None)
    probe.reset_peak()
    assert probe.power_report() == {'available': False}
