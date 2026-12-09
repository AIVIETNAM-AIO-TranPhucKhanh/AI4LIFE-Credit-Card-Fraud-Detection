"""Check real frozen estimators through loopback API, CLI and Streamlit AppTest."""

import argparse
import copy
import csv
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd

from scripts.smoke_research_serving import (
    _wait,
    batch_score,
    cli_score,
    dashboard_score,
    request_model,
)
from src.models.registry import Registry
from src.pipeline.inference import scoring_session

_ROOT = Path(__file__).resolve().parents[1]


def cli_csv(registry, entry, fixture):
    target = fixture["transaction"]
    history = fixture.get("history", [])
    mode = "replay" if history else "batch"
    with TemporaryDirectory(prefix="ai4life-frozen-csv-") as folder:
        path = Path(folder)
        source, output = path / "input.csv", path / "scored.csv"
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(target))
            writer.writeheader()
            writer.writerows([*history, target])
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.predict",
                "--frozen",
                "--registry",
                str(registry),
                mode,
                "--dataset",
                entry["dataset"],
                "--version",
                entry["model_version"],
                "--input",
                str(source),
                "--output",
                str(output),
                "--chunk-size",
                "1",
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        with output.open(newline="", encoding="utf-8") as stream:
            row = list(csv.DictReader(stream))[-1]
    return {
        **row,
        "review_alert": row["review_alert"] == "True",
        "risk_score": float(row["risk_score"]),
        "applied_threshold": float(row["applied_threshold"]),
    }


def policy_boundary(reg, entry, fixture):
    profile, threshold = entry["feature_profile"], entry["threshold"]
    tests = []
    for score in (
        np.nextafter(threshold, -np.inf),
        threshold,
        np.nextafter(threshold, np.inf),
    ):
        session = scoring_session(
            reg,
            entry["dataset"],
            entry["model_version"],
            history=profile == "sparkov-history-v2",
        )
        if "history" in fixture:
            session.seed_sparkov(
                pd.DataFrame(fixture["history"]), pd.DataFrame([fixture["transaction"]])
            )
        with patch(
            "src.pipeline.inference.risk_scores", return_value=np.array([score])
        ):
            result = session.score(pd.DataFrame([fixture["transaction"]]))[0]
        tests.append({"score_hex": float(score).hex(), "alert": result["review_alert"]})
    assert [row["alert"] for row in tests] == [False, True, True]
    return tests


def malformed_inputs(client, entries, fixtures):
    outcomes = {}
    for entry in entries:
        dataset, profile = entry["dataset"], entry["feature_profile"]
        base = {
            "dataset": dataset,
            "version": entry["model_version"],
            **fixtures[profile],
        }
        cases = {}
        missing = {"ulb": "V14", "ieee-cis": "ProductCD", "sparkov": "category"}[
            dataset
        ]
        amount = {"ulb": "Amount", "ieee-cis": "TransactionAmt", "sparkov": "amt"}[
            dataset
        ]
        for tag in (
            "missing_field",
            "unknown_field",
            "nonfinite",
            "unseen_category",
            "wrong_mode",
        ):
            if tag == "unseen_category" and dataset == "ulb":
                continue
            if tag == "wrong_mode" and dataset != "sparkov":
                continue
            payload = copy.deepcopy(base)
            tx = payload["transaction"]
            if tag == "missing_field":
                tx.pop(missing)
            elif tag == "unknown_field":
                tx["not_in_schema"] = 1
            elif tag == "nonfinite":
                tx[amount] = "inf"
            elif tag == "unseen_category":
                tx["category" if dataset == "sparkov" else "ProductCD"] = (
                    "synthetic_new_token"
                )
            elif "history" in payload:
                payload.pop("history")
            else:
                payload["history"] = fixtures["sparkov-history-v2"]["history"]
            response = client.post("/predict", json=payload)
            expected = 200 if tag == "unseen_category" else 422
            assert response.status_code == expected, (
                profile,
                tag,
                response.status_code,
            )
            cases[tag] = response.status_code
        outcomes[profile] = cases
    for tag, body in (
        ("duplicate_key", '{"dataset":"ulb","dataset":"ulb"}'),
        ("truncated_json", '{"dataset":'),
        ("nonstandard_json_nan", '{"dataset":"ulb","x":NaN}'),
    ):
        response = client.post(
            "/predict", content=body, headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
        outcomes[tag] = response.status_code
    history = next(x for x in entries if x["feature_profile"] == "sparkov-history-v2")
    source = copy.deepcopy(fixtures[history["feature_profile"]])
    source["history"][0]["trans_date_trans_time"] = source["transaction"][
        "trans_date_trans_time"
    ]
    assert (
        client.post(
            "/predict",
            json={**source, "dataset": "sparkov", "version": history["model_version"]},
        ).status_code
        == 422
    )
    outcomes["history_same_timestamp"] = 422
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    args = parser.parse_args()
    registry = args.registry.resolve(strict=True)
    fixtures = json.loads(
        (_ROOT / "tests/fixtures/synthetic/frozen-scoring.json").read_text(
            encoding="utf-8"
        )
    )
    reg = Registry(registry, frozen=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ.update(
        AI4LIFE_API_PORT=str(port),
        AI4LIFE_REGISTRY=str(registry),
        AI4LIFE_FROZEN_RELEASE="1",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
    )
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-access-log",
    ]
    evidence = {}
    with (
        subprocess.Popen(command, stdout=sys.stderr) as proc,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30
        ) as client,
    ):
        try:
            _wait(client, proc)
            entries = client.get("/models").json()
            assert len(entries) == 4 and not any(
                entry["is_default"] for entry in entries
            )
            for entry in entries:
                profile = entry["feature_profile"]
                cases = fixtures[profile]
                threshold = entry["threshold"]
                results = {
                    "model_version": entry["model_version"],
                    "threshold_hex": threshold.hex(),
                    "boundary": policy_boundary(reg, entry, cases["negative"]),
                    "scenarios": {},
                }
                for name, fixture in cases.items():
                    rows = {
                        "api": request_model(client, entry, {profile: fixture}),
                        "cli": cli_score(registry, entry, fixture),
                        "dashboard": dashboard_score(entry, fixture),
                        "http_batch_or_replay": batch_score(client, entry, fixture),
                        "cli_batch_or_replay": cli_csv(registry, entry, fixture),
                    }
                    decision = name == "positive"
                    for result in rows.values():
                        assert result["review_alert"] == decision
                        assert result["decision"] == (
                            "manual_review" if decision else "normal_processing"
                        )
                        assert result["applied_threshold"].hex() == threshold.hex()
                        assert result["model_version"] == entry["model_version"]
                        assert result["feature_profile"] == profile
                    scores = {
                        interface: row["risk_score"] for interface, row in rows.items()
                    }
                    assert max(scores.values()) - min(scores.values()) < 2e-7
                    results["scenarios"][name] = scores
                evidence[profile] = results
            negatives = {
                profile: scenarios["negative"]
                for profile, scenarios in fixtures.items()
            }
            evidence["input_validation"] = malformed_inputs(client, entries, negatives)
        finally:
            proc.terminate()
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
