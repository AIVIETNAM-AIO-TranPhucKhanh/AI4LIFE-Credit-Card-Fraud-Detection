"""Verify the local HTTP API, CLI and Streamlit against fitted research bundles."""

import argparse
import csv
import io
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx
import numpy as np
from streamlit.testing.v1 import AppTest

from scripts.benchmark_development import _timing
from src.features.ieee_native import RAW as IEEE_RAW
from src.features.native import SPARKOV_HISTORY_PROFILE
from src.training.core import write_new_json


def transactions():
    sparkov = {
        "trans_num": "target",
        "trans_date_trans_time": "2020-01-01 00:00:02",
        "cc_num": "01234",
        "merchant": "m",
        "category": "food",
        "amt": 8.0,
    }
    return {
        "ulb-native-v1": {
            "transaction": {
                **{f"V{i}": 0.1 for i in range(1, 29)},
                "Time": 2,
                "Amount": 8,
            }
        },
        "ieee-cis-native-v1": {
            "transaction": dict.fromkeys(IEEE_RAW)
            | {
                "TransactionID": 123,
                "TransactionDT": 10,
                "TransactionAmt": 8,
                "ProductCD": "W",
            }
        },
        "sparkov-cold-v1": {"transaction": sparkov},
        SPARKOV_HISTORY_PROFILE: {
            "transaction": sparkov,
            "history": [
                {
                    **sparkov,
                    "trans_num": "past",
                    "trans_date_trans_time": "2020-01-01 00:00:01",
                }
            ],
        },
    }


def request_model(api, entry, by_profile):
    source = by_profile[entry["feature_profile"]]
    body = {"dataset": entry["dataset"], "version": entry["model_version"], **source}
    response = api.post("/predict", json=body)
    response.raise_for_status()
    result = response.json()
    assert result["model_version"] == body["version"]
    assert result["applied_threshold"] == entry["threshold"]
    assert result["review_alert"] == (result["risk_score"] >= entry["threshold"])
    return result


def batch_score(api, entry, source):
    target = source["transaction"]
    params = {"dataset": entry["dataset"], "version": entry["model_version"]}
    if "history" in source:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(target))
        writer.writeheader()
        writer.writerows([*source["history"], target])
        response = api.post(
            "/predict/csv",
            params={**params, "replay": "true"},
            content=buf.getvalue(),
            headers={"Content-Type": "text/csv"},
        )
        index = -1
    else:
        changed_field = {
            "ulb": {"Time": 3},
            "ieee-cis": {"TransactionID": 124},
            "sparkov": {"trans_num": "another"},
        }[entry["dataset"]]
        response = api.post(
            "/predict/batch",
            json={**params, "transactions": [target, {**target, **changed_field}]},
        )
        index = 0
    response.raise_for_status()
    return response.json()[index]


def cli_score(registry, entry, source):
    with TemporaryDirectory(prefix="ai4life-cli-smoke-") as folder:
        tx = Path(folder) / "target.json"
        tx.write_text(json.dumps(source["transaction"]), encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "scripts.predict",
            "--registry",
            str(registry),
            "single",
            "--dataset",
            entry["dataset"],
            "--version",
            entry["model_version"],
            "--input",
            str(tx),
        ]
        if "history" in source:
            history = Path(folder) / "history.json"
            history.write_text(json.dumps(source["history"]), encoding="utf-8")
            cmd += ["--history", str(history)]
        return json.loads(subprocess.check_output(cmd, text=True, timeout=30))


def dashboard_score(entry, source):
    app_path = Path(__file__).resolve().parents[1] / "dashboard/app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.selectbox[0].set_value(entry["dataset"]).run()
    if "history" in source:
        app.radio[0].set_value("Single with event history").run()
    app.selectbox[1].set_value(entry["model_version"]).run()
    assert len(app.dataframe[0].value) == 2  # both rank budgets surfaced
    app.text_area[0].set_value(json.dumps(source["transaction"])).run()
    if "history" in source:
        app.text_area[1].set_value(json.dumps(source["history"])).run()
    app.button[0].click().run()
    assert not list(app.exception) and not list(app.error)
    assert app.metric[2].value == repr(entry["threshold"])
    return app.session_state["decisions"][0]


def _wait(api, proc):
    deadline = monotonic() + 25
    while monotonic() < deadline and proc.poll() is None:
        try:
            response = api.get("/health")
            response.raise_for_status()
            return
        except (httpx.TransportError, httpx.HTTPStatusError):
            sleep(0.15)
    raise RuntimeError("Local API did not start")


def smoke(registry, logs):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = {
        **os.environ,
        "AI4LIFE_REGISTRY": str(registry.resolve()),
        "AI4LIFE_API_PORT": str(port),
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    os.environ["AI4LIFE_API_PORT"] = str(port)
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    cmd = [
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
    with (
        logs.open("x", encoding="utf-8") as handle,
        subprocess.Popen(
            cmd, env=env, stdout=handle, stderr=subprocess.STDOUT
        ) as process,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as api,
    ):
        try:
            _wait(api, process)
            response = api.get("/models")
            response.raise_for_status()
            entries = response.json()
            assert len(entries) == 32 and not any(row["is_default"] for row in entries)
            records = transactions()
            assert {row["feature_profile"] for row in entries} == set(records)
            checked, loopback = {}, {}
            for entry in entries:
                version = entry["model_version"]
                single = request_model(api, entry, records)
                batched = batch_score(api, entry, records[entry["feature_profile"]])
                np.testing.assert_allclose(
                    batched["risk_score"], single["risk_score"], atol=2e-7
                )
                assert batched["review_alert"] == single["review_alert"]
                checked[version] = single
                loopback[version] = _timing(
                    lambda entry=entry: request_model(api, entry, records), 20
                )
            selection = {
                "ulb-native-v1": "random_forest",
                "sparkov-cold-v1": "mlp",
                SPARKOV_HISTORY_PROFILE: "xgboost",
                "ieee-cis-native-v1": "autoencoder",
            }
            smoke_results = {}
            for entry in entries:
                profile = entry["feature_profile"]
                if selection[profile] != entry["model_name"]:
                    continue
                baseline = checked[entry["model_version"]]
                for score in (
                    cli_score(registry, entry, records[profile]),
                    dashboard_score(entry, records[profile]),
                ):
                    np.testing.assert_allclose(
                        score["risk_score"], baseline["risk_score"], atol=1e-12
                    )
                    assert score["review_alert"] == baseline["review_alert"]
                smoke_results[profile] = entry["model_version"]
            return {
                "http_models": sorted(checked),
                "batch_or_replay_models": sorted(checked),
                "warm_loopback_latency": loopback,
                "cli_dashboard_profiles": smoke_results,
                "input": "unlabelled synthetic",
            }
        finally:
            process.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--http-log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_new_json(args.output, smoke(args.registry, args.http_log))


if __name__ == "__main__":
    main()
