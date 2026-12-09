"""HTTP and CLI cross-route parity on small, genuinely fitted estimators."""

import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from scripts.predict import predict_csv
from src.api.app import MAX_BYTES, create_app
from src.features.native import (
    RAW_FIELDS,
    SPARKOV_COLD_PROFILE,
    SPARKOV_HISTORY_PROFILE,
    FeatureSession,
)
from src.models.registry import Registry
from src.pipeline.inference import InputError, ScoringSession


def records(dataset):
    if dataset == "ulb":
        return [
            {**{f"V{j}": i * 0.1 for j in range(1, 29)}, "Time": i, "Amount": i + 1}
            for i in range(10)
        ]
    return [
        {
            "trans_num": f"evt{i}",
            "trans_date_trans_time": f"2020-01-01 12:00:{i // 2:02d}",
            "cc_num": "001234567890123456789",
            "merchant": "store",
            "category": "food",
            "amt": 10,
        }
        for i in range(10)
    ]


@pytest.fixture()
def registry(tmp_path):
    registry = Registry(tmp_path / "registry")
    for dataset, signal, profile, version in (
        ("ulb", "Amount", "ulb-native-v1", "v1"),
        ("sparkov", "prior_count", SPARKOV_HISTORY_PROFILE, "v1"),
        ("sparkov", "amt", SPARKOV_COLD_PROFILE, "cold"),
    ):
        raw = pd.DataFrame(records(dataset))
        features = FeatureSession(
            dataset, sparkov_history=profile != SPARKOV_COLD_PROFILE
        ).transform(raw)
        classifier = make_pipeline(
            ColumnTransformer([("signal", "passthrough", [signal])]),
            LogisticRegression(),
        )
        classifier.fit(features, [0] * 5 + [1] * 5)
        registry.publish(
            {
                "dataset": dataset,
                "feature_profile": profile,
                "schema_version": "1",
                "model_version": version,
                "model_name": "logistic",
                "raw_fields": RAW_FIELDS[dataset],
                "feature_names": list(features),
                "threshold": float(classifier.predict_proba(features.iloc[:1])[0, 1]),
                "score_semantics": "Uncalibrated review priority",
                "training_config": {},
                "evaluation": {
                    "context": "independent transactions",
                    "rows": 10,
                    "fp": 1,
                    "n_alerts": 6,
                    "alert_rate": 0.6,
                    "budgets": {
                        "0.005": {
                            "k": 0,
                            "recall": 0,
                            "precision": None,
                            "fraud_amount_recall": 0,
                        }
                    },
                },
                "environment": {},
                "data_fingerprint": hashlib.sha256(
                    raw.to_csv(index=False).encode()
                ).hexdigest(),
            },
            classifier,
            default=True,
        )
    return registry


@pytest.mark.parametrize("dataset", ["ulb", "sparkov"])
def test_real_http_and_fresh_process_parity(registry, tmp_path, dataset):
    client = TestClient(create_app(registry))
    source = records(dataset)
    res = client.post(
        "/predict/batch", json={"dataset": dataset, "transactions": source}
    )
    assert res.status_code == 200, res.text
    batch = res.json()
    body = {"dataset": dataset, "transaction": source[0]}
    single = client.post("/predict", json=body).json()
    assert single["risk_score"] == pytest.approx(batch[0]["risk_score"])
    assert (
        single["review_alert"] and single["decision"] == "manual_review"
    )  # exact threshold
    csv_path, target = tmp_path / "source.csv", tmp_path / "replay.csv"
    pd.DataFrame(source).to_csv(csv_path, index=False)
    score_csv = client.post(
        f"/predict/csv?dataset={dataset}&replay=true",
        content=csv_path.read_bytes(),
        headers={"content-type": "text/csv"},
    )
    assert score_csv.status_code == 200, score_csv.text
    replay = score_csv.json()
    if dataset == "ulb":
        assert replay == batch
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.predict",
            "--registry",
            str(registry.root),
            "replay",
            "--dataset",
            dataset,
            "--input",
            str(csv_path),
            "--output",
            str(target),
            "--chunk-size",
            "1",
        ],
        check=True,
        capture_output=True,
    )
    streamed = pd.read_csv(target)
    assert streamed["risk_score"].tolist() == pytest.approx(
        [item["risk_score"] for item in replay]
    )
    assert streamed["transaction_id"].tolist() == [
        item["transaction_id"] for item in replay
    ]
    if dataset == "sparkov":
        assert (
            replay[0]["risk_score"] == replay[1]["risk_score"] < replay[2]["risk_score"]
        )
        # Calls are independent even after a successful batch or a rejected request.
        assert (
            client.post(
                "/predict", json={"dataset": dataset, "transaction": source[2]}
            ).json()["risk_score"]
            == single["risk_score"]
        )
    assert client.get("/health").json()["registered_models"] == 3
    assert {entry["dataset"] for entry in client.get("/models").json()} == {
        "ulb",
        "sparkov",
    }


def test_invalid_http_payloads_are_bounded_and_private(registry):
    client = TestClient(create_app(registry))
    tx = records("sparkov")[0]
    for body in (
        {"dataset": "sparkov", "transactions": []},
        {"dataset": "sparkov", "transactions": [tx, tx]},
        {"dataset": "sparkov", "transactions": [{**tx, "is_fraud": 1}]},
        {"dataset": "sparkov", "transactions": [{**tx, "cc_num": 1.5}]},
        {"dataset": "ulb", "transactions": [tx]},
        {"dataset": "sparkov", "transactions": [tx], "model_path": "unused"},
    ):
        response = client.post("/predict/batch", json=body)
        assert response.status_code == 422
        assert tx["cc_num"] not in response.text
    assert (
        client.post(
            "/predict", json={"dataset": "missing", "transaction": tx}
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/predict",
            json={"dataset": "sparkov", "version": "missing", "transaction": tx},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/predict", content=b"{}", headers={"content-type": "text/plain"}
        ).status_code
        == 415
    )
    assert (
        client.post(
            "/predict",
            content=b'{"dataset":"ulb","dataset":"sparkov","transaction":{}}',
            headers={"content-type": "application/json"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/predict",
            content=b"x" * (MAX_BYTES + 1),
            headers={"content-type": "application/json"},
        ).status_code
        == 413
    )
    assert (
        client.post(
            "/predict/csv?dataset=ulb",
            content="Time,Time\n1,2",
            headers={"content-type": "text/csv"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/predict/csv?dataset=ulb",
            content="x\n" + "1\n" * 1001,
            headers={"content-type": "text/csv"},
        ).status_code
        == 413
    )


def test_cli_replay_failure_does_not_publish_partial_output(registry, tmp_path):
    source, target = tmp_path / "broken.csv", tmp_path / "result.csv"
    rows = records("ulb")
    rows[4]["Time"] = 0
    pd.DataFrame(rows).to_csv(source, index=False)
    session = ScoringSession("ulb", *registry.load("ulb"))
    with pytest.raises(InputError, match="order"):
        predict_csv(session, source, target, 2, True)
    assert not target.exists()
    assert not list(tmp_path.glob(".predictions-*"))
    target.write_text("prior evidence", encoding="utf-8")
    with pytest.raises(InputError, match="exists"):
        predict_csv(session, source, target, 2, True)
    assert target.read_text(encoding="utf-8") == "prior evidence"


def test_cli_single_csv_schema_and_integrity(registry, tmp_path):
    sample = records("ulb")[0]
    path = tmp_path / "one.json"
    path.write_text(json.dumps(sample), encoding="utf-8")
    cmd = [
        sys.executable,
        "-m",
        "scripts.predict",
        "--registry",
        str(registry.root),
        "single",
        "--dataset",
        "ulb",
        "--input",
        str(path),
    ]
    row = json.loads(subprocess.check_output(cmd))
    assert row["review_alert"] and row["model_version"] == "v1"
    estimator = registry.root / "ulb/v1/estimator.joblib"
    estimator.write_bytes(estimator.read_bytes() + b"modified")
    client = TestClient(create_app(registry))
    assert (
        client.post(
            "/predict", json={"dataset": "ulb", "transaction": sample}
        ).status_code
        == 503
    )


def test_sparkov_explicit_history_and_mode_validation(registry):
    client = TestClient(create_app(registry))
    source = records("sparkov")
    body = {"dataset": "sparkov", "transaction": source[2], "history": source[:2]}
    result = client.post("/predict", json=body)
    assert result.status_code == 200, result.text
    expected = ScoringSession("sparkov", *registry.load("sparkov")).score(
        pd.DataFrame(source[:3])
    )[-1]
    assert result.json() == expected
    for invalid in (
        [source[3]],
        [{**source[0], "cc_num": "another"}],
        [source[0], source[0]],
        [source[4]],
    ):
        assert (
            client.post("/predict", json={**body, "history": invalid}).status_code
            == 422
        )
    assert (
        client.post(
            "/predict", json={**body, "history": [], "version": "v1"}
        ).status_code
        == 422
    )
    assert client.post("/predict", json={**body, "version": "cold"}).status_code == 422
    cold = client.post("/predict", json={**body, "history": []}).json()
    assert cold["feature_profile"] == SPARKOV_COLD_PROFILE
    assert (
        cold
        == client.post(
            "/predict/batch", json={"dataset": "sparkov", "transactions": source}
        ).json()[2]
    )
    assert client.get("/models").json()[0]["validation"]["budgets"]["0.005"]["k"] == 0


def test_dashboard_offline_budget_table_matches_selected_profile(registry, monkeypatch):
    from pathlib import Path

    testing = pytest.importorskip("streamlit.testing.v1")
    client = TestClient(create_app(registry))

    class LocalAPI:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, body=None, headers=None):
            reply = client.request(method, path, content=body, headers=headers)
            self.reply = type(
                "Reply",
                (),
                {"status": reply.status_code, "read": lambda _: reply.content},
            )()

        def getresponse(self):
            return self.reply

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPConnection", LocalAPI)
    app = testing.AppTest.from_file(str(Path.cwd() / "dashboard/app.py")).run()
    assert not app.exception
    assert "Recall@K" in app.dataframe[0].value.columns
    assert "Fraud amount recall@K" in app.dataframe[0].value.columns
    assert app.dataframe[0].value["Budget"].tolist() == ["0.5%"]
    app.radio[0].set_value("Chronological replay").run()
    assert app.selectbox[1].value == "v1"
    assert not app.exception


def test_exact_and_adjacent_threshold_decisions(registry, monkeypatch):
    import math

    client = TestClient(create_app(registry))
    threshold = registry.load("ulb", "v1")[0]["threshold"]
    for risk, review in (
        (math.nextafter(threshold, -math.inf), False),
        (threshold, True),
        (math.nextafter(threshold, math.inf), True),
    ):
        monkeypatch.setattr(
            "src.pipeline.inference.risk_scores", lambda *a, value=risk: [value]
        )
        response = client.post(
            "/predict",
            json={"dataset": "ulb", "version": "v1", "transaction": records("ulb")[0]},
        )
        assert response.status_code == 200
        assert response.json()["review_alert"] is review
        assert response.json()["applied_threshold"].hex() == threshold.hex()
