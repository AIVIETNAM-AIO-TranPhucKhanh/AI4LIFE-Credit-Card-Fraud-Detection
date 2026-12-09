"""Assemble and exercise the four explicit Platt policies in a portable registry."""

import json
import subprocess
import sys
from time import perf_counter

import joblib
import numpy as np

from research.optimization.common import OLD, PROFILES, ROOT, cohorts, save
from scripts.smoke_research_serving import (
    batch_score,
    cli_score,
    dashboard_score,
    request_model,
    transactions,
)
from src.features.native import RAW_FIELDS, FeatureSession
from src.models.calibration import CalibratedEstimator
from src.models.registry import Registry
from src.models.scoring import risk_scores


def run():
    # Reconstruct from checked base and fitted calibration irrespective of the
    # training interpreter's __main__. Never deserialize a script-local class.
    reg = Registry(ROOT / "release-registry")
    orig = Registry(OLD / "registry")
    evidence = {}
    for profile, (dataset, feature_profile, _) in PROFILES.items():
        version = f"opt-r1-{profile}-platt"
        interim = ROOT / "registry" / dataset / version
        m = json.loads((interim / "metadata.json").read_text(encoding="utf-8"))
        base = m["training_config"]["parent_version"]
        _, est = orig.load(dataset, base)
        platt, _ = joblib.load(
            ROOT / "decisions" / profile / (m["model_name"] + "-calibrators.joblib")
        )
        reg.publish(m, CalibratedEstimator(est, platt))
        data = cohorts(profile)
        meta, restored = reg.load(dataset, version)
        q = risk_scores(restored, data.valid)
        assert int((q >= meta["threshold"]).sum()) == m["evaluation"]["n_alerts"]
        from sklearn.metrics import average_precision_score

        assert (
            average_precision_score(data.y_valid, q)
            == m["evaluation"]["average_precision"]
        )
        # Online path throughput includes native features plus full scoring.
        from src.pipeline.inference import record_frame, scoring_session

        rows = transactions()[feature_profile]
        target = record_frame([rows["transaction"]], dataset)
        native = target[RAW_FIELDS[dataset]]
        feature = FeatureSession(
            dataset, sparkov_history=profile == "sparkov-history"
        ).transform(native)
        if hasattr(est, "steps"):
            encoded = est[:-1].transform(feature)

            def predict_only(est=est, encoded=encoded):
                return est.steps[-1][1].predict_proba(encoded)
        else:

            def predict_only(est=est, feature=feature):
                return est.predict_proba(feature)

        def full(
            dataset=dataset, version=version, profile=profile, rows=rows, target=target
        ):
            session = scoring_session(
                reg, dataset, version, history=profile == "sparkov-history"
            )
            if "history" in rows:
                session.seed_sparkov(record_frame(rows["history"], dataset), target)
            return session.score(target)

        timings = {}
        for label, fn in (
            ("core_single_full", full),
            ("base_estimator_single", predict_only),
        ):
            fn()
            samples = []
            for _ in range(101):
                t = perf_counter()
                fn()
                samples.append((perf_counter() - t) * 1000)
            timings[label] = dict(
                zip(
                    ("p50", "p95", "p99"),
                    np.percentile(samples, [50, 95, 99]).tolist(),
                    strict=True,
                )
            )
        evidence[profile] = {"portable_version": version, "latency_ms": timings}
    fixtures = transactions()
    import os
    import socket

    import httpx

    from scripts.smoke_research_serving import _wait

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ["AI4LIFE_API_PORT"] = str(port)
    env = {**os.environ, "AI4LIFE_REGISTRY": str(reg.root)}
    with (
        (ROOT / "loopback.log").open("x", encoding="utf-8") as log,
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as proc,
    ):
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}") as api:
                _wait(api, proc)
                for entry in api.get("/models").json():
                    profile = next(
                        k
                        for k, v in PROFILES.items()
                        if v[1] == entry["feature_profile"]
                    )
                    source = fixtures[entry["feature_profile"]]
                    single = request_model(api, entry, fixtures)
                    for other in (
                        batch_score(api, entry, source),
                        cli_score(reg.root, entry, source),
                        dashboard_score(entry, source),
                    ):
                        np.testing.assert_allclose(
                            single["risk_score"], other["risk_score"], atol=2e-7
                        )
                        assert single["review_alert"] == other["review_alert"]
                    samples = []
                    for _ in range(101):
                        t = perf_counter()
                        request_model(api, entry, fixtures)
                        samples.append((perf_counter() - t) * 1000)
                    evidence[profile]["http_loopback_ms"] = np.percentile(
                        samples, [50, 95, 99]
                    ).tolist()
        finally:
            proc.terminate()
    save(ROOT / "serving.json", evidence)


if __name__ == "__main__":
    run()
