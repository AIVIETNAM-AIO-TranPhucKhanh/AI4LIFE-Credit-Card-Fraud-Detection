# Kiểm thử đọc dữ liệu, chấm điểm, xuất kết quả và các luồng thao tác trên dashboard.
from io import BytesIO

import joblib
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
    scored_csv,
    threshold_curve,
)
from dashboard.services.data_service import ROOT, demo_dataset, open_upload
from dashboard.services.model_service import (
    AMOUNT,
    PATTERN,
    model_catalog,
    score,
    score_dataset,
)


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
    dataset = open_upload("test.csv", f"{header}\n{rows}".encode())
    assert dataset.fields.family == family
    one = dataset.frame.iloc[[0]].drop(columns=dataset.fields.label)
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
    source = open_upload("labels.csv", b"amount,is_fraud,scan_score\n10,0,x\n20,1,y\n30,,z\n40,1,w")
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


def test_unlabeled_and_invalid_inputs():
    source = open_upload("unlabeled.csv", b"amount\n10\n11")
    metrics = evaluate(source, np.array([0.7, 0.1]), 0.5)
    assert metrics.labeled == 0 and metrics.ap is None and metrics.f1 is None
    for invalid in (b"id\n1", b"Amount\n", b"Amount\ninf", b"Amount,Class\n12,2"):
        with pytest.raises(ValueError):
            open_upload("bad.csv", invalid)
    assert len(demo_dataset().frame) > 0


def test_saved_pipeline_preserves_feature_order_and_preprocessing(tmp_path):
    source = open_upload("scoring.csv", b"Amount,V1,Class\n1,2,0\n4,2.4,0\n5,1.1,1\n8,.2,1")
    features = ["V1", "Amount"]
    pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(
        source.frame[features], source.frame["Class"]
    )
    directory = tmp_path / "models"
    directory.mkdir()
    joblib.dump(pipeline, directory / "risk.joblib")
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    models = model_catalog(tmp_path)
    assert len(models) == 3
    np.testing.assert_allclose(
        score_dataset(models[0], source), pipeline.predict_proba(source.frame[features])[:, 1]
    )
    other = open_upload("wrong.csv", b"amount\n1")
    with pytest.raises(ValueError, match="Missing model inputs"):
        score_dataset(models[0], other)


def test_local_sample_discovery_with_empty_project_and_parquet(tmp_path):
    assert data_service.dataset_catalog(tmp_path) == {}
    directory = tmp_path / "samples"
    directory.mkdir()
    source = directory / "example.parquet"
    pd.DataFrame({"amount": [4.0, 6.5], "time_seconds": [0, 30]}).to_parquet(source)
    ((label, found),) = data_service.dataset_catalog(tmp_path).items()
    dataset = data_service.open_local(label, found)
    assert dataset.frame["amount"].tolist() == [4.0, 6.5]
    assert dataset.fields.label is None


def test_navigation_single_batch_and_live_threshold(tmp_path, monkeypatch):
    path = tmp_path / "test.csv"
    path.write_text("Amount,Time,V14,Class\n10,0,1,0\n1000,10,-10,1\n20,12,.5,0", encoding="utf-8")
    monkeypatch.setattr(data_service, "dataset_catalog", lambda: {"Test sample": path})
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
