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


@pytest.fixture
def make_symlink():
    """Create a symlink, or skip where Windows withholds the privilege."""

    def create(link, target):
        try:
            link.symlink_to(target)
        except OSError as error:
            # WinError 1314: symlinks need Developer Mode or an elevated shell.
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Enable Windows Developer Mode to run symlink checks")
            raise

    return create
