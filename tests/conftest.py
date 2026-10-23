"""Shared test isolation."""
import pytest


@pytest.fixture(autouse=True)
def _private_hash_cache(tmp_path, monkeypatch):
    """Input hashing caches by path; tests must never write the repository's results/.hash_cache.json."""
    from embodiq import pipeline
    monkeypatch.setattr(pipeline, 'HASH_CACHE', tmp_path / '.hash_cache.json')
