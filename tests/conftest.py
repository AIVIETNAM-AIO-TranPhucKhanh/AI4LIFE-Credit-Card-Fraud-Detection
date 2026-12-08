import hashlib

import pytest

from src.preprocessing.source_identity import DEVELOPMENT_SHA256


@pytest.fixture
def admit_development_fixture(monkeypatch):
    """Fixtures explicitly attest synthetic content without a production bypass."""

    def admit(dataset, path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setitem(DEVELOPMENT_SHA256[dataset], digest, "synthetic-fixture")
        return path

    return admit
