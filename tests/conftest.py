# Chuẩn bị fixture cho kiểm tra nguồn dữ liệu đã xác thực và liên kết tệp.
import hashlib

import pytest

from src.preprocessing.source_identity import DEVELOPMENT_SHA256


@pytest.fixture
def file_symlink():
    def create(link, target):
        try:
            link.symlink_to(target)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Windows does not grant this process the privilege to create symlinks.")
            raise

    return create


@pytest.fixture
def admit_development_fixture(monkeypatch):
    """Fixtures explicitly attest synthetic content without a production bypass."""

    def admit(dataset, path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setitem(DEVELOPMENT_SHA256[dataset], digest, "synthetic-fixture")
        return path

    return admit
