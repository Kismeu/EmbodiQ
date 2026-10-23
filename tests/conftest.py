"""Shared test isolation."""
import pytest


@pytest.fixture(autouse=True)
def _private_results_state(tmp_path, monkeypatch):
    """Tests must not share machine-wide state under the repository's results/: the input-hash
    cache, and the per-GPU locks a real evaluation on this machine may be holding."""
    from embodiq import pipeline
    # in this process, and through the environment for child controllers the tests spawn
    monkeypatch.setattr(pipeline, 'HASH_CACHE', tmp_path / '.hash_cache.json')
    monkeypatch.setattr(pipeline, 'GPU_LOCKS', tmp_path / '.gpu_locks')
    monkeypatch.setenv('EMBODIQ_HASH_CACHE', str(tmp_path / '.hash_cache.json'))
    monkeypatch.setenv('EMBODIQ_GPU_LOCKS_DIR', str(tmp_path / '.gpu_locks'))
