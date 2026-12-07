# Kiểm thử huấn luyện, báo cáo phát triển và nạp lại bundle của Core.
"""Development-only end-to-end training, bundle reload and evidence protection."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.import_kan4 import verified_bytes
from src.features.native import RAW_FIELDS, FeatureSession
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development
from src.training.core import DEFAULT_CONFIG, make_model, train


def test_fit_compare_repeat_and_reload(tmp_path, admit_development_fixture):
    rng = np.random.default_rng(154)
    n = 1200
    raw = pd.DataFrame(rng.normal(size=(n, 30)), columns=RAW_FIELDS["ulb"])
    raw["Time"] = np.arange(n)
    raw["Amount"] = raw["Amount"].abs()
    raw["Class"] = raw["V1"].gt(1.2).astype(str).replace({"True": "1", "False": "0"})
    # This value would break evaluation if holdout labels entered development.
    raw.loc[int(n * 0.8) :, "Class"] = "sealed"
    path = tmp_path / "creditcard.csv"
    raw.to_csv(path, index=False)
    admit_development_fixture("ulb", path)
    config_file = tmp_path / "config.json"
    config = json.loads(DEFAULT_CONFIG.read_text())
    config["catboost"]["iterations"] = 10
    config_file.write_text(json.dumps(config))
    reports = tmp_path / "reports"
    registry = tmp_path / "models"
    first = train("ulb", path, "run-one", registry, reports, config_path=config_file, report_training=True)
    assert set(first["models"]) == {"dummy", "logistic", "catboost", "isolation_forest"}
    assert first["winner"] != "dummy"
    again = train("ulb", path, "run-two", registry, reports, config_path=config_file)
    assert again["winner"] == first["winner"]
    assert not (reports / "ulb" / "run-two" / "training-comparison.json").exists()
    training = json.loads((reports / "ulb" / "run-one" / "training-comparison.json").read_text())
    assert training["evaluation_split"] == "train"
    assert training["holdout"] == "not scored"
    assert training["manifest_sha256"] == first["manifest_sha256"]
    for name, measured in first["models"].items():
        assert (
            measured["average_precision"] == again["models"][name]["average_precision"]
        )
        assert measured["threshold"] == again["models"][name]["threshold"]
        assert measured["rows"] == 240
        assert measured["fit_warnings"] == []
        in_sample = training["models"][name]
        assert in_sample["rows"] == 720
        assert in_sample["fraud_cases"] == int(raw.loc[:719, "Class"].eq("1").sum())
        assert in_sample["threshold"] == measured["threshold"]
        assert in_sample["model_version"] == measured["model_version"]
        assert measured["precision_recall_curve"]["recall"] == again["models"][name]["precision_recall_curve"]["recall"]
    with pytest.raises(FileExistsError):
        train("ulb", path, "run-one", registry, reports, config_path=config_file)
    _, validation, _, _, _ = load_development("ulb", path)
    features = FeatureSession("ulb").transform(validation)
    return_model = Registry(registry).load("ulb")
    meta, model = return_model
    assert meta["model_version"] == again["models"][again["winner"]]["model_version"]
    assert len(risk_scores(model, features)) == 240


def test_frozen_converter_refuses_modified_bytes(tmp_path):
    fixture = tmp_path / "release.json"
    fixture.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verified_bytes(fixture, "0" * 64)


def test_lightgbm_unseen_level_matches_single_and_batch():
    config = json.loads(DEFAULT_CONFIG.read_text())
    frame = pd.DataFrame({"amt": np.arange(200), "category": ["online", "pos"] * 100})
    labels = (frame["amt"] > 100).astype(int)
    model = make_model("lightgbm", list(frame.columns), ["category"], config)
    model.fit(frame, labels)
    incoming = pd.DataFrame({"amt": [110, 70], "category": ["never_seen", "online"]})
    batch = risk_scores(model, incoming)
    for pos, score in enumerate(batch):
        assert risk_scores(model, incoming.iloc[[pos]])[0] == score
