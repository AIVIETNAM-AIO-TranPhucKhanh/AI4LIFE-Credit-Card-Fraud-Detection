# Kiểm thử đọc dữ liệu, chấm điểm, xuất kết quả và các luồng thao tác trên dashboard.
import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from dashboard.services import data_service
from dashboard.services.analytics import (
    alert_queue,
    evaluate,
    labeled_scores,
    report,
    scored_csv,
    threshold_curve,
)
from dashboard.services.data_service import (
    ROOT,
    DevelopmentSource,
    demo_dataset,
    open_local,
    open_upload,
    validate,
)
from dashboard.services.model_service import (
    AMOUNT,
    PATTERN,
    model_catalog,
    score,
    score_dataset,
)
from dashboard.ui import pages
from src.preprocessing.team_catalog import TEAM_PROTOCOLS


def _pin(monkeypatch, path, protocol=TEAM_PROTOCOLS["ulb"]):
    item = {
        "manifest": str(path), "sha256": sha256(path.read_bytes()).hexdigest(),
        "dataset": "ulb", "protocol": protocol,
    }
    monkeypatch.setenv("AI4LIFE_DEVELOPMENT_CATALOGS", json.dumps([item]))
    return item


def _standard_fixture(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = [{"path": "raw/ulb/synthetic.csv", "size_bytes": 1, "sha256": "a" * 64}]
    splits = {}
    for split, clocks, amounts, labels, offset in (
        ("train", [0, 10, 12], [10, 2000, 20], [0, 1, 0], 0),
        ("val", [64800, 65000], [70, 90], [0, 1], 3),
    ):
        path = tmp_path / f"{split}.csv"
        pd.DataFrame({
            "transaction_id": [f"ulb-{'a' * 20}-{offset + i}" for i in range(len(clocks))],
            "time_seconds": clocks, "amount": amounts, "is_fraud": labels,
        }).to_csv(path, index=False)
        splits[split] = {
            "role": "development", "file": path.name, "rows": len(clocks),
            "frauds": sum(labels), "sha256": sha256(path.read_bytes()).hexdigest(),
            "first_time_seconds": min(clocks), "last_time_seconds": max(clocks),
        }
    splits["test"] = {
        "role": "final_test", "file": "test.csv", "rows": 2, "frauds": 1,
        "sha256": "b" * 64, "first_time_seconds": 86400, "last_time_seconds": 86401,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "dataset": "ulb", "split_version": 3,
        "split_strategy": {"method": "chronological"},
        "cutoffs_seconds": {"val": 64800, "test": 86400},
        "source": {
            "files": files,
            "content_revision": sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
        },
        "features": {"numeric": ["amount"], "categorical": []},
        "splits": splits,
    }), encoding="utf-8")
    return manifest


@pytest.mark.parametrize(
    "header,rows,family",
    [
        ("Amount,Time,V14,Class", "22,0,-3,1\n300,5,2,0", "ULB"),
        (
            "amt,trans_date_trans_time,cc_num,is_fraud",
            "22,2020-01-01 00:00:00,0009,1\n300,2020-01-01 09:00:00,0012,0",
            "Sparkov",
        ),
        ("TransactionAmt,TransactionID,isFraud", "22,00041,1\n300,00042,0", "IEEE-CIS"),
        ("amount,time_seconds,is_fraud", "22,0,1\n300,5,0", "Shared"),
    ],
)
def test_same_transaction_scores_alone_and_in_batch_without_target(header, rows, family):
    dataset = open_upload("transactions.csv", f"{header}\n{rows}".encode())
    assert dataset.fields.family == family
    assert dataset.fields.label is None
    one = dataset.frame.iloc[[0]]
    frame, fields = data_service.validate(one)
    for model in (PATTERN, AMOUNT):
        batch = score_dataset(model, dataset)
        assert score(model, frame, fields)[0] == pytest.approx(batch[0])
        assert evaluate(dataset, batch, 0).flagged == 2
        assert evaluate(dataset, batch, 1).flagged == 0
    if family == "IEEE-CIS":
        assert alert_queue(dataset, np.array([0.9, 0.1]), 0.5)["Transaction"].tolist() == ["00041"]
    if family == "Sparkov":
        assert dataset.frame["cc_num"].tolist() == ["0009", "0012"]


def test_exact_cutoff_partial_labels_and_export_alignment():
    # Kiểm tra phép phân tích khi fixture giả lập chỉ có nhãn cho một phần giao dịch.
    frame, fields = validate(pd.DataFrame({
        "time_seconds": [20, 21, 22, 23], "amount": [10, 20, 30, 40],
        "is_fraud": [0, 1, None, 1], "scan_score": list("xyzw"),
    }))
    source = data_service.Dataset("Synthetic", "partial", frame, fields, "synthetic")
    scores = np.array([0, 0.5, 1, 0.1])
    metrics = evaluate(source, scores, 0.5)
    assert (metrics.labeled, metrics.tn, metrics.fp, metrics.fn, metrics.tp) == (3, 1, 0, 1, 1)
    assert (metrics.flagged, metrics.amount) == (2, 50)
    assert metrics.f1 == pytest.approx(2 / 3)
    labels, known = labeled_scores(source, scores)
    sweep = threshold_curve(labels, known).iloc[50]
    assert sweep["F1"] == pytest.approx(metrics.f1)
    assert alert_queue(source, scores, 0.5).index.tolist() == [2, 1]
    result = pd.read_csv(BytesIO(scored_csv(source, scores, 0.5, PATTERN)))
    assert result["source_scan_score"].tolist() == ["x", "y", "z", "w"]
    assert result["scan_score"].tolist() == scores.tolist()
    assert result["scan_flagged"].tolist() == [False, True, True, False]
    assert evaluate(source, scores, 1).flagged == 1


def test_upload_discards_labels_and_cannot_evaluate_even_when_renamed():
    source = open_upload("validation.csv", b"amount,Class,isFraud,target\n20,0,0,0\n300,1,1,1")
    assert source.frame.columns.tolist() == ["amount"] and not source.allows_evaluation
    scores = np.array([0.1, 0.9])
    # Ngăn tính số liệu cả khi một caller đưa nhầm nhãn vào đối tượng ngoài tập phát triển.
    frame, fields = data_service.validate(source.frame.assign(Class=[0, 1]))
    for dataset in (source, replace(source, frame=frame, fields=fields, split="test")):
        metrics = evaluate(dataset, scores, 0.5)
        summary = report(dataset, PATTERN, 0.5, metrics)
        assert summary["labeled_transactions"] == 0 and summary["confusion_matrix"] is None
        assert summary["average_precision"] is None and summary["f1"] is None
        assert len(labeled_scores(dataset, scores)[0]) == 0
    assert b"Class" not in scored_csv(source, scores, 0.5, PATTERN)


def test_sparkov_upload_preserves_numeric_looking_core_tokens():
    text = (
        "trans_num,trans_date_trans_time,cc_num,merchant,category,amt\n"
        "0001,2020-01-01 00:00:00,0009,0012,007,12.50\n"
    )
    uploaded = open_upload("transactions.csv", text.encode()).frame
    assert uploaded.loc[0, ["trans_num", "cc_num", "merchant", "category"]].tolist() == [
        "0001",
        "0009",
        "0012",
        "007",
    ]

    inference = pytest.importorskip("src.pipeline.inference")
    native = pytest.importorskip("src.features.native")
    expected = next(inference.csv_chunks(StringIO(text), 1))
    pd.testing.assert_frame_equal(
        native.FeatureSession("sparkov", sparkov_history=False).transform(uploaded),
        native.FeatureSession("sparkov", sparkov_history=False).transform(expected),
    )


def test_invalid_inputs():
    for invalid in (b"id\n1", b"Amount\n", b"Amount\ninf", b"Amount,Class, Class\n12,0,1"):
        with pytest.raises(ValueError):
            open_upload("bad.csv", invalid)
    assert demo_dataset().allows_evaluation


def test_unregistered_artifact_is_not_loaded(tmp_path, monkeypatch):
    monkeypatch.delenv("AI4LIFE_REGISTRY", raising=False)
    directory = tmp_path / "models"
    directory.mkdir()
    (directory / "risk.joblib").write_bytes(b"unregistered")
    assert model_catalog(tmp_path) == [PATTERN, AMOUNT]


def test_registered_model_uses_core_session_and_rechecks_integrity(tmp_path, monkeypatch):
    registry_module = pytest.importorskip("src.models.registry")
    inference = pytest.importorskip("src.pipeline.inference")
    native = pytest.importorskip("src.features.native")
    monkeypatch.delenv("AI4LIFE_REGISTRY", raising=False)

    raw = pd.DataFrame({field: np.arange(1, 9) for field in native.RAW_FIELDS["ulb"]})
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    features = native.FeatureSession("ulb").transform(raw)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(features, labels)
    registry_path = tmp_path / registry_module.DEFAULT_REGISTRY
    registry = registry_module.Registry(registry_path)
    metadata = {
        "dataset": "ulb",
        "model_version": "fixture",
        "model_name": "logistic",
        "schema_version": "1",
        "feature_profile": "ulb-native-v1",
        "threshold": 0.61,
        "raw_fields": native.RAW_FIELDS["ulb"],
        "feature_names": features.columns.tolist(),
        "score_semantics": "fraud-risk",
        "data_fingerprint": "a" * 64,
        "training_config": {},
        "evaluation": {},
        "environment": {},
    }
    registry.publish(metadata, pipeline)
    source = open_upload("transactions.csv", raw.assign(Class=labels).to_csv(index=False).encode())
    models = model_catalog(tmp_path)
    assert len(models) == 3
    model = models[-1]
    expected = inference.scoring_session(registry, "ulb", "fixture").score(raw)
    assert model.threshold == expected[0]["applied_threshold"]
    np.testing.assert_allclose(score_dataset(model, source), [row["risk_score"] for row in expected])
    broken = open_upload("incomplete.csv", b"Amount,Time\n10,0")
    with pytest.raises(ValueError, match="Missing Core Engine inputs"):
        score_dataset(model, broken)

    monkeypatch.setenv("AI4LIFE_REGISTRY", str(registry_path))
    monkeypatch.setattr(data_service, "dataset_catalog", dict)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.button(key="nav_1").click().run()
    app.sidebar.selectbox(key="active_model").set_value(model).run()
    app.sidebar.slider(key="threshold").set_value(0.9).run()
    next(button for button in app.button if button.label == "Check transaction").click().run()
    assert not app.exception and not app.error
    assert any("Threshold 0.61" in element.proto.body for element in app.get("html"))

    (registry_path / "ulb" / "fixture" / "estimator.joblib").write_bytes(b"modified bundle")
    with pytest.raises(ValueError, match="Estimator checksum mismatch"):
        score_dataset(model, source)


@pytest.mark.parametrize("configuration", ["{", "{}"])
def test_malformed_catalog_config_keeps_synthetic_scoring_available(monkeypatch, configuration):
    monkeypatch.setenv("AI4LIFE_DEVELOPMENT_CATALOGS", configuration)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.button(key="nav_0").click().run()
    assert not app.exception
    assert "must be a JSON list" in app.warning[0].value
    assert app.selectbox(key="source").value == data_service.DEMO_SOURCE
    app.button(key="nav_2").click().run()
    app.radio(key="batch_source").set_value("Active dataset").run()
    app.button(key="run_batch").click().run()
    assert not app.exception and not app.error
    assert any(button.label == "Download all scored rows" for button in app.get("download_button"))


def test_invalid_catalog_entry_does_not_block_a_valid_approved_entry(tmp_path, monkeypatch):
    approved = _pin(monkeypatch, _standard_fixture(tmp_path))
    wrong_pin = {**approved, "sha256": "0" * 64}
    monkeypatch.setenv("AI4LIFE_DEVELOPMENT_CATALOGS", json.dumps([{}, wrong_pin, approved]))
    sources = data_service.dataset_catalog(tmp_path)
    assert len(sources) == 2
    assert all(open_local(name, source).allows_evaluation for name, source in sources.items())


def test_catalog_excludes_holdout_and_unverified_samples(tmp_path, monkeypatch):
    manifest = _standard_fixture(tmp_path / "processed" / "training" / "ulb" / "v3-fixture")
    raw = tmp_path / "raw" / "ulb" / "creditcard.csv"
    raw.parent.mkdir(parents=True)
    raw.write_text("Time,Amount,Class\n86400,50,1\n", encoding="utf-8")
    monkeypatch.delenv("AI4LIFE_DEVELOPMENT_CATALOGS", raising=False)
    assert not data_service.dataset_catalog(tmp_path)
    _pin(monkeypatch, manifest)
    sources = data_service.dataset_catalog(tmp_path)
    assert {source.split for source in sources.values()} == {"train", "val"}
    validation = next(source for source in sources.values() if source.split == "val")
    assert open_local("Validation", validation).allows_evaluation
    with pytest.raises(ValueError, match="Choose a train or validation"):
        open_local("Holdout", replace(validation, split="test"))
    with pytest.raises(ValueError, match="operator-approved"):
        open_local("Outside", replace(validation, path=tmp_path / "not-approved.json"))
    manifest.with_name("val.csv").write_text("synthetic renamed reserved file")
    with pytest.raises(ValueError, match="checksum mismatch"):
        open_local("Validation", validation)


def test_catalog_refuses_a_hardlinked_development_projection(tmp_path, monkeypatch):
    manifest = _standard_fixture(tmp_path)
    _pin(monkeypatch, manifest)
    validation = next(source for source in data_service.dataset_catalog().values() if source.split == "val")
    (tmp_path / "alias.csv").hardlink_to(tmp_path / "val.csv")
    with pytest.raises(ValueError, match="unaliased"):
        open_local("Validation", validation)


def test_core_native_catalog_uses_verified_development_rows(tmp_path, monkeypatch):
    native = pytest.importorskip("src.features.native")
    raw = pd.DataFrame({field: np.arange(1, 5) for field in native.RAW_FIELDS["ulb"]})
    raw["Class"] = [0, 1, 0, 1]
    splits = {}
    for split, start in (("train", 0), ("validation", 2)):
        path = tmp_path / f"{split}.csv"
        raw.iloc[start:start+2].to_csv(path, index=False)
        splits[split] = {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest(), "rows": 2}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "scope": "development", "dataset": "ulb", "source_sha256": "a"*64,
        "validation_start": 3, "development_end": 5, "splits": splits,
    }))
    _pin(monkeypatch, manifest, "custodian-pinned-development-csv-v1")
    sources = data_service.dataset_catalog(tmp_path)
    validation = next(source for source in sources.values() if source.split == "val")
    assert open_local("Validation", validation).frame["Time"].tolist() == [3, 4]


def test_legacy_ulb_validation_is_hidden_after_holdout_boundary_changes(tmp_path, monkeypatch):
    legacy = tmp_path / "manifest.json"
    legacy.write_text(json.dumps({
        "dataset": "ulb", "split_version": 2, "cutoffs_seconds": {"val": 20, "test": 41},
    }))
    item = _pin(monkeypatch, legacy)
    assert not data_service.dataset_catalog(tmp_path)
    with pytest.raises(ValueError, match="incompatible"):
        open_local("Legacy", DevelopmentSource(legacy, "ulb", "val", item["sha256"], item["protocol"]))


def test_batch_upload_uses_submitted_threshold(monkeypatch):
    upload = BytesIO(b"amount,Class\n3000,1\n10,0")
    upload.name = "validation.csv"
    monkeypatch.setattr(data_service, "dataset_catalog", dict)
    monkeypatch.setattr(pages.st, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.button(key="nav_2").click().run()
    assert app.sidebar.selectbox(key="source").options == ["Synthetic demo"]
    app.button(key="run_batch").click().run()
    assert not app.exception and not app.error and len(app.dataframe[0].value) == 1
    app.sidebar.slider(key="threshold").set_value(1.0).run()
    assert len(app.dataframe[0].value) == 1
    app.button(key="run_batch").click().run()
    assert not app.dataframe
    assert not any(b.label.startswith("Set threshold to") for b in app.button)


def test_navigation_single_batch_and_live_threshold(tmp_path, monkeypatch):
    _pin(monkeypatch, _standard_fixture(tmp_path))
    sources = data_service.dataset_catalog(tmp_path)
    monkeypatch.setattr(data_service, "dataset_catalog", lambda: sources)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    overview = app.sidebar.button(key="nav_0")
    assert overview.label == "Fraud Overview"
    overview.click().run()
    assert not app.exception and not app.error and len(app.dataframe) == 1
    assert any("<h1>Fraud Overview</h1>" in item.proto.body for item in app.get("html"))
    first_amount = app.dataframe[0].value.iloc[0]["Amount"]
    next(b for b in app.button if b.label == "Inspect first row").click().run()
    details = app.dataframe[-1].value.set_index("Feature")["Value"]
    assert float(details["amount"]) == first_amount
    app.sidebar.slider(key="threshold").set_value(1.0).run()
    assert not app.exception and len(app.dataframe) == 0
    next(b for b in app.button if b.label.startswith("Set threshold to")).click().run()
    assert app.sidebar.slider(key="threshold").value < 1 and len(app.dataframe) == 1
    app.sidebar.slider(key="threshold").set_value(1.0).run()
    app.sidebar.button(key="nav_1").click().run()
    next(b for b in app.button if b.label == "Check transaction").click().run()
    assert not app.exception and not app.error
    assert "checked_transaction" in app.session_state
    app.sidebar.button(key="nav_2").click().run()
    app.radio(key="batch_source").set_value("Active dataset").run()
    app.button(key="run_batch").click().run()
    assert not app.exception and not app.error
    assert any(b.label == "Download all scored rows" for b in app.get("download_button"))
    app.sidebar.button(key="nav_3").click().run()
    assert app.dataframe[0].value["Alerts"].tolist() == [0, 0]
    app.slider(key="lab_threshold").set_value(0.0).run()
    assert app.sidebar.slider(key="threshold").value == 0.0
    assert app.dataframe[0].value["Alerts"].tolist() == [3, 3]
    app.sidebar.slider(key="threshold").set_value(0.6).run()
    assert app.slider(key="lab_threshold").value == 0.6
    app.radio(key="curve_view").set_value("Precision–recall curve").run()
    assert not app.exception and not app.error
