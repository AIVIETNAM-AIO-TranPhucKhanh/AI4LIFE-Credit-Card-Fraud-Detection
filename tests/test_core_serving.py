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
from src.features.native import RAW_FIELDS, FeatureSession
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
    for dataset, signal in (("ulb", "Amount"), ("sparkov", "prior_count")):
        raw = pd.DataFrame(records(dataset))
        features = FeatureSession(dataset).transform(raw)
        classifier = make_pipeline(
            ColumnTransformer([("signal", "passthrough", [signal])]),
            LogisticRegression(),
        )
        classifier.fit(features, [0] * 5 + [1] * 5)
        registry.publish(
            {
                "dataset": dataset,
                "feature_profile": f"{dataset}-native-v1",
                "schema_version": "1",
                "model_version": "v1",
                "model_name": "logistic",
                "raw_fields": RAW_FIELDS[dataset],
                "feature_names": list(features),
                "threshold": float(classifier.predict_proba(features.iloc[:1])[0, 1]),
                "score_semantics": "Uncalibrated review priority",
                "training_config": {},
                "evaluation": {},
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
    assert score_csv.json() == batch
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
        [item["risk_score"] for item in batch]
    )
    assert streamed["transaction_id"].tolist() == [
        item["transaction_id"] for item in batch
    ]
    if dataset == "sparkov":
        assert batch[0]["risk_score"] == batch[1]["risk_score"] < batch[2]["risk_score"]
        # Calls are independent even after a successful batch or a rejected request.
        assert (
            client.post(
                "/predict", json={"dataset": dataset, "transaction": source[2]}
            ).json()["risk_score"]
            == single["risk_score"]
        )
    assert client.get("/health").json()["registered_models"] == 2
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
        {"dataset": "sparkov", "transactions": list(reversed(records("sparkov")))},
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
    target.write_text("prior evidence")
    with pytest.raises(InputError, match="exists"):
        predict_csv(session, source, target, 2, True)
    assert target.read_text() == "prior evidence"


def test_cli_single_csv_schema_and_integrity(registry, tmp_path):
    sample = records("ulb")[0]
    path = tmp_path / "one.json"
    path.write_text(json.dumps(sample))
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
