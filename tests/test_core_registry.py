import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.features.native import RAW_FIELDS
from src.models.registry import BundleError, ModelUnavailable, Registry


def fixture_bundle():
    feat = pd.DataFrame({"Amount": [2.0, 19.0, 23.0, 0.0]})
    model = LogisticRegression().fit(feat, [0, 1, 1, 0])
    meta = {
        "dataset": "ulb",
        "model_name": "logistic",
        "model_version": "v1",
        "schema_version": "1",
        "feature_profile": "ulb-native-v1",
        "raw_fields": RAW_FIELDS["ulb"],
        "feature_names": ["Amount"],
        "data_fingerprint": "0" * 64,
        "threshold": 0.5,
        "evaluation": {},
        "environment": {},
        "training_config": {},
        "score_semantics": "review priority",
    }
    return meta, model


def test_registry_write_once_and_default_switch(tmp_path):
    registry = Registry(tmp_path)
    meta, model = fixture_bundle()
    registry.publish(meta, model, default=True)
    with pytest.raises(FileExistsError):
        registry.publish(meta, model)
    assert registry.list_models()[0]["is_default"]
    first = registry.load("ulb")[1]
    assert first is registry.load("ulb")[1]
    meta["model_version"] = "v2"
    registry.publish(meta, model, default=True)
    assert Registry(tmp_path).load("ulb")[0]["model_version"] == "v2"
    assert registry.load("ulb")[1] is not first
    for path in ["../", "/tmp", ".."]:
        with pytest.raises(BundleError):
            registry.load("ulb", path)
    with pytest.raises(ModelUnavailable):
        registry.load("sparkov", "v1")


@pytest.mark.parametrize("damage", ["blob", "threshold", "schema", "symlink"])
def test_reject_corrupted_or_incompatible_bundles(tmp_path, damage, make_symlink):
    meta, model = fixture_bundle()
    reg = Registry(tmp_path)
    reg.publish(meta, model, default=True)
    folder = tmp_path / "ulb/v1"
    if damage == "blob":
        with (folder / "estimator.joblib").open("ab") as f:
            f.write(b"changed")
    elif damage == "symlink":
        original = folder / "estimator.joblib"
        real = original.rename(folder / "other.joblib")
        make_symlink(original, real)
    else:
        path = folder / "metadata.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        if damage == "threshold":
            m["threshold"] = 0.314159
        else:
            m["schema_version"] = "2"
        path.write_text(json.dumps(m), encoding="utf-8")
        if damage == "schema":
            (folder / "metadata.sha256").write_text(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                encoding="utf-8",
            )
    with pytest.raises(BundleError):
        reg.load("ulb")


def test_concurrent_publication_is_complete(tmp_path):
    meta, estimator = fixture_bundle()

    def publish():
        try:
            Registry(tmp_path).publish(meta, estimator)
            return 1
        except OSError:
            return 0

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(lambda _: publish(), range(2))) == 1
    assert Registry(tmp_path).load("ulb", "v1")[0]["dataset"] == "ulb"


def test_artifact_listing_verifies_checksum_without_loading(tmp_path, monkeypatch):
    registry = Registry(tmp_path)
    metadata, model = fixture_bundle()
    row = registry.publish(metadata, model)
    monkeypatch.setattr(
        "src.models.registry.joblib.load", lambda *a: pytest.fail("listing deserialized an estimator"),
    )
    assert registry.list_models(verify_artifacts=True)[0]["artifact_sha256"] == row["artifact_sha256"]
    artifact = tmp_path / "ulb" / row["model_version"] / "estimator.joblib"
    artifact.write_bytes(b"changed synthetic bundle")
    assert len(registry.list_models()) == 1
    assert registry.list_models(verify_artifacts=True) == []
