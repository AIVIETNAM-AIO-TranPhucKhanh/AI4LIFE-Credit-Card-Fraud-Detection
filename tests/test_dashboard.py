# Kiểm thử đọc dữ liệu, chấm điểm, xuất kết quả và các luồng thao tác trên dashboard.
import json
from dataclasses import replace
from io import BytesIO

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
)
from dashboard.services.model_service import (
    AMOUNT,
    PATTERN,
    model_catalog,
    score,
    score_dataset,
)
from dashboard.ui import pages
from src.preprocessing.dataset_manifest import SPLIT_ROLES, SPLIT_VERSION, sha256_file


def _split_directory(data_dir, *, dataset="ulb", train=None, validation=None):
    directory = data_dir / "processed" / "training" / dataset / "v3-fixture"
    directory.mkdir(parents=True)
    stratified = dataset == "s6e11"
    manifest = {
        "dataset": dataset,
        "split_version": SPLIT_VERSION,
        "split_strategy": {"method": "stratified" if stratified else "chronological"},
        "cutoffs_seconds": None if stratified else {"val": 20, "test": 40},
        "splits": {},
    }
    overrides = {"train": train, "val": validation}
    for name, time in (("train", 19), ("val", 20), ("test", 40)):
        frame = overrides.get(name)
        if frame is None:
            frame = pd.DataFrame({
                "transaction_id": [f"{name}-1"],
                "time_seconds": [None if stratified else time],
                "amount": [500],
                "is_fraud": [1],
            })
        file = directory / f"{name}.csv"
        frame.to_csv(file, index=False)
        label = "is_fraud" if "is_fraud" in frame else "Class"
        manifest["splits"][name] = {
            "file": file.name, "role": SPLIT_ROLES[name], "sha256": sha256_file(file),
            "rows": len(frame), "frauds": int(frame[label].sum()),
        }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory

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

def test_exact_cutoff_partial_labels_and_export_alignment(tmp_path):
    validation = pd.DataFrame({
        "transaction_id": ["v1", "v2", "v3", "v4"], "time_seconds": [20, 21, 22, 23],
        "amount": [10, 20, 30, 40], "is_fraud": [0, 1, np.nan, 1], "scan_score": ["x", "y", "z", "w"],
    })
    path = _split_directory(tmp_path, validation=validation) / "val.csv"
    source = open_local("Validation", DevelopmentSource(path, "ulb", "val"))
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
    standard = raw.rename(columns={"Time": "time_seconds", "Amount": "amount"}).assign(
        transaction_id=[f"ulb-{i}" for i in range(len(raw))], is_fraud=labels,
    )
    split_directory = _split_directory(tmp_path, train=standard)
    prepared = open_local("Train", DevelopmentSource(split_directory / "train.csv", "ulb", "train"))
    np.testing.assert_allclose(score_dataset(model, prepared), [row["risk_score"] for row in expected])
    broken = open_upload("incomplete.csv", b"Amount,Time\n10,0")
    with pytest.raises(ValueError, match="Missing Core Engine inputs"):
        score_dataset(model, broken)

    monkeypatch.setenv("AI4LIFE_REGISTRY", str(registry_path))
    monkeypatch.setattr(data_service, "dataset_catalog", dict)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.selectbox(key="active_model").set_value(model).run()
    app.sidebar.slider(key="threshold").set_value(0.9).run()
    app.sidebar.button(key="nav_1").click().run()
    next(button for button in app.button if button.label == "Check transaction").click().run()
    assert not app.exception and not app.error
    assert any("Threshold 0.61" in element.proto.body for element in app.get("html"))

    (registry_path / "ulb" / "fixture" / "estimator.joblib").write_bytes(b"modified bundle")
    with pytest.raises(ValueError, match="Estimator checksum mismatch"):
        score_dataset(model, source)

def test_catalog_excludes_holdout_and_unverified_samples(tmp_path):
    directory = _split_directory(tmp_path)
    for file in (
        "samples/renamed_holdout.csv", "raw/ulb/creditcard.csv",
        "samples/sparkov/fraudTest.csv",
        "samples/ulb/creditcard.csv",
    ):
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Do not read this source", encoding="utf-8")

    sources = data_service.dataset_catalog(tmp_path)
    assert {source.split for source in sources.values()} == {"train", "val"}
    assert {source.path.name for source in sources.values()} == {"train.csv", "val.csv"}
    for label, source in sources.items():
        assert open_local(label, source).allows_evaluation
    with pytest.raises(ValueError, match="Choose a train or validation"):
        open_local("Holdout", DevelopmentSource(directory / "test.csv", "ulb", "test"))

    # Ngăn một tập được chép nhầm dưới tên val.csv lọt vào các phép đánh giá.
    (directory / "val.csv").write_bytes((directory / "test.csv").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        open_local("Validation", sources["ULB · Validation"])

def test_catalog_rejects_legacy_manifests_and_invalid_chronological_rows(tmp_path):
    legacy = tmp_path / "processed" / "training" / "ulb" / "v2-fixture"
    legacy.mkdir(parents=True)
    (legacy / "manifest.json").write_text('{"dataset":"ulb","cutoffs_seconds":{"val":20,"test":40}}')
    (legacy / "val.csv").write_text("time_seconds,amount,is_fraud\n45,100,1\n")
    frame = pd.DataFrame({"transaction_id": ["too-late"], "time_seconds": [40], "amount": [100], "is_fraud": [1]})
    directory = _split_directory(tmp_path, validation=frame)
    sources = data_service.dataset_catalog(tmp_path)
    assert all(item.path.parent == directory for item in sources.values())
    with pytest.raises(ValueError, match="outside its development time window"):
        open_local("Validation", sources["ULB · Validation"])

def test_stratified_test_stays_out_of_model_and_threshold_lab(tmp_path, monkeypatch):
    directory = _split_directory(tmp_path, dataset="s6e11")
    sources = data_service.dataset_catalog(tmp_path)
    monkeypatch.setattr(data_service, "dataset_catalog", lambda: sources)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    selector = app.sidebar.selectbox(key="source")
    assert set(selector.options) == {"S6E11 · Train", "S6E11 · Validation", "Synthetic demo"}
    selector.set_value("S6E11 · Validation").run()
    app.sidebar.button(key="nav_3").click().run()
    assert not app.exception and not app.error
    assert app.slider(key="lab_threshold")

    (directory / "val.csv").write_bytes((directory / "test.csv").read_bytes())
    app.run()
    assert any("checksum" in element.value for element in app.error)
    assert not any(element.key == "lab_threshold" for element in app.slider)

def test_batch_upload_uses_submitted_threshold(monkeypatch):
    upload = BytesIO(b"amount,Class\n3000,1\n10,0")
    upload.name = "validation.csv"
    monkeypatch.setattr(data_service, "dataset_catalog", dict)
    monkeypatch.setattr(pages.st, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert app.sidebar.selectbox(key="source").options == ["Synthetic demo"]
    app.sidebar.button(key="nav_2").click().run()
    app.button(key="run_batch").click().run()
    assert not app.exception and not app.error and len(app.dataframe[0].value) == 1
    app.sidebar.slider(key="threshold").set_value(1.0).run()
    assert len(app.dataframe[0].value) == 1
    app.button(key="run_batch").click().run()
    assert not app.dataframe
    assert not any(b.label.startswith("Set threshold to") for b in app.button)

def test_navigation_single_batch_and_live_threshold(tmp_path, monkeypatch):
    train = pd.DataFrame({
        "transaction_id": ["t1", "t2", "t3"], "Amount": [10, 1000, 20], "Time": [0, 10, 12],
        "V14": [1, -10, 0.5], "Class": [0, 1, 0], "time_seconds": [0, 10, 12],
    })
    _split_directory(tmp_path, train=train)
    sources = data_service.dataset_catalog(tmp_path)
    monkeypatch.setattr(data_service, "dataset_catalog", lambda: sources)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception and not app.error and len(app.dataframe) == 1
    first_amount = app.dataframe[0].value.iloc[0]["Amount"]
    next(b for b in app.button if b.label == "Inspect first row").click().run()
    details = app.dataframe[-1].value.set_index("Feature")["Value"]
    assert float(details["Amount"]) == first_amount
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
