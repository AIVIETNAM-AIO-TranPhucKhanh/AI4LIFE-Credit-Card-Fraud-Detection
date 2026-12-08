# Kiểm thử bảng so sánh, ghép bundle đúng phạm vi và bảo vệ dữ liệu holdout.
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

from dashboard.services.comparison import comparison_catalog
from scripts.evaluate import main as evaluate_main
from scripts.train import main as train_main
from src.evaluation.core import evaluate
from src.features.native import (
    RAW_FIELDS,
    SPARKOV_COLD_PROFILE,
    SPARKOV_HISTORY_PROFILE,
)
from src.models.registry import Registry

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    registry_path = tmp_path / "registry"
    registry = Registry(registry_path)
    reports = tmp_path / "reports"
    monkeypatch.setenv("AI4LIFE_REGISTRY", str(registry_path))
    monkeypatch.setenv("AI4LIFE_REPORTS", str(reports))

    def create(
        run_id,
        *,
        dataset="ulb",
        profile="ulb-native-v1",
        names=("dummy", "logistic"),
        window=100,
        with_curve=True,
    ):
        path = reports / dataset / run_id
        path.mkdir(parents=True)
        size = 401
        n_train = 642
        features = pd.DataFrame({"amount": np.arange(n_train, dtype=float) / n_train})
        labels = (features["amount"] > 0.90).to_numpy(dtype=int)
        ids = np.arange(n_train)
        index = np.r_[0:350, 591:642]
        manifest = {
            "dataset": dataset,
            "source_sha256": sha256(dataset.encode()).hexdigest(),
            "train_rows": n_train,
            "train_fraud": int(labels.sum()),
            "validation_rows": size,
            "validation_fraud": int(labels[index].sum()),
            "validation_start_time": window,
        }
        manifest_path = path / "data-manifest.json"
        write_json(manifest_path, manifest)
        shared = {
            "dataset": dataset,
            "run_id": run_id,
            "feature_profile": profile,
            "holdout": "not scored",
            "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        }
        validation = {**shared, "evaluation_split": "validation", "models": {}}
        training = {**shared, "evaluation_split": "train", "models": {}}
        for name in names:
            estimator = (
                DummyClassifier() if name == "dummy" else LogisticRegression()
            ).fit(features, labels)
            version = f"{run_id}-{name}"
            scores = estimator.predict_proba(features)[:, 1]
            evaluation = evaluate(
                labels[index],
                scores[index],
                features["amount"].to_numpy()[index],
                ids[index],
                0.61,
                include_curve=with_curve,
            )
            registry.publish(
                {
                    "dataset": dataset,
                    "model_version": version,
                    "model_name": name,
                    "feature_profile": profile,
                    "schema_version": "1",
                    "feature_names": features.columns.tolist(),
                    "raw_fields": RAW_FIELDS[dataset],
                    "score_semantics": "manual review priority",
                    "threshold": evaluation["threshold"],
                    "evaluation": evaluation,
                    "data_fingerprint": manifest["source_sha256"],
                    "training_config": {},
                    "environment": {},
                },
                estimator,
            )
            validation["models"][name] = {"model_version": version, **evaluation}
            training["models"][name] = {
                "model_version": version,
                **evaluate(
                    labels,
                    scores,
                    features["amount"],
                    ids,
                    0.61,
                    include_curve=with_curve,
                ),
            }
        write_json(path / "comparison.json", validation)
        write_json(path / "training-comparison.json", training)
        return path, validation, training

    return create, registry_path


def test_catalog_requires_matching_scope_and_verified_bundle(experiment):
    create, registry = experiment
    create("base")
    create("same-cohort", names=("dummy",))
    create("other-cohort", window=200)
    create(
        "history",
        dataset="sparkov",
        profile=SPARKOV_HISTORY_PROFILE,
        names=("logistic",),
    )
    cold, report, _ = create(
        "cold", dataset="sparkov", profile=SPARKOV_COLD_PROFILE, names=("dummy",)
    )
    report["models"]["logistic"] = {
        **report["models"]["dummy"],
        "model_version": "history-logistic",
    }
    write_json(cold / "comparison.json", report)
    (registry / "ulb" / "base-dummy" / "estimator.joblib").write_bytes(b"broken")

    catalog = comparison_catalog()
    pools = {
        frozenset(choices)
        for scope, choices in catalog.items()
        if scope.split == "validation"
    }
    assert pools == {
        frozenset(("base-logistic", "same-cohort-dummy")),
        frozenset(("other-cohort-dummy", "other-cohort-logistic")),
        frozenset(("cold-dummy",)),
        frozenset(("history-logistic",)),
    }


def test_holdout_is_excluded_even_with_registered_versions(experiment):
    create, _ = experiment
    valid, report, training = create("valid")
    holdout, labeled_test, _ = create("labeled-test")
    labeled_test["evaluation_split"] = "test"
    write_json(holdout / "comparison.json", labeled_test)
    write_json(
        valid / "training-comparison.json", {**training, "evaluation_split": "holdout"}
    )
    report["folds"] = [
        {
            "fold": "Final",
            "evaluation_split": "test",
            "cohort_sha256": "b" * 64,
            "models": report["models"],
        }
    ]
    write_json(valid / "comparison.json", report)

    catalog = comparison_catalog()
    assert len(catalog) == 1
    ((scope, models),) = catalog.items()
    assert scope.split == "validation"
    assert set(models) == {"valid-dummy", "valid-logistic"}
    assert all(not row.folds for row in models.values())


def test_non_object_report_manifest_skips_only_its_run(experiment):
    create, _ = experiment
    malformed, report, _ = create("malformed")
    create("valid", names=("logistic",))
    manifest = malformed / "data-manifest.json"
    write_json(manifest, [])
    report["manifest_sha256"] = sha256(manifest.read_bytes()).hexdigest()
    write_json(malformed / "comparison.json", report)

    catalog = comparison_catalog()
    assert catalog
    assert all(set(models) == {"valid-logistic"} for models in catalog.values())


def test_pinned_validation_export_retains_registered_curve(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.random((40, len(RAW_FIELDS["ulb"]))), columns=RAW_FIELDS["ulb"])
    frame["Time"] = np.arange(len(frame))
    frame["Class"] = np.arange(len(frame)) % 2
    splits = {}
    for split, part in (("train", frame.iloc[:20]), ("validation", frame.iloc[20:])):
        path = tmp_path / f"{split}.csv"
        part.to_csv(path, index=False)
        splits[split] = {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest(), "rows": 20}
    manifest = tmp_path / "manifest.json"
    doc = {
        "scope": "development", "schema_version": 1, "dataset": "ulb",
        "source_sha256": "a" * 64, "validation_start": 20, "development_end": 40,
        "splits": splits,
    }
    write_json(manifest, doc)
    registry = tmp_path / "registry"
    args = [
        "--dataset", "ulb", "--catalog", str(manifest),
        "--catalog-sha256", sha256(manifest.read_bytes()).hexdigest(),
        "--registry", str(registry),
    ]
    monkeypatch.setattr(sys, "argv", [
        "train", *args, "--run-id", "fixture", "--model", "logistic",
        "--reports", str(tmp_path / "train-reports"),
    ])
    train_main()

    reports = tmp_path / "dashboard-reports"
    monkeypatch.setattr(sys, "argv", [
        "evaluate", *args, "--version", "fixture-logistic",
        "--dashboard-reports", str(reports),
    ])
    evaluate_main()
    monkeypatch.setenv("AI4LIFE_REGISTRY", str(registry))
    monkeypatch.setenv("AI4LIFE_REPORTS", str(reports))
    ((scope, models),) = comparison_catalog().items()
    registered, _ = Registry(registry).load("ulb", "fixture-logistic")
    row = models["fixture-logistic"]
    assert scope.split == "validation"
    assert row.metrics["precision_recall_curve"] == registered["evaluation"]["precision_recall_curve"]
    assert row.curve is not None
    assert row.metrics["threshold"].hex() == registered["threshold"].hex()

    manifest.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    args[args.index("--catalog-sha256") + 1] = sha256(manifest.read_bytes()).hexdigest()
    monkeypatch.setattr(sys, "argv", [
        "evaluate", *args, "--version", "fixture-logistic",
        "--dashboard-reports", str(reports),
    ])
    with pytest.raises(ValueError, match="fitted bundle"):
        evaluate_main()


def test_default_comparison_budget_switch_and_model_selection(experiment):
    create, _ = experiment
    path, validation, training = create("fixture")
    validation["folds"] = [
        {
            "fold": "Early",
            "evaluation_split": "validation",
            "cohort_sha256": "1" * 64,
            "models": validation["models"],
        },
        {
            "fold": "Late",
            "evaluation_split": "validation",
            "cohort_sha256": "2" * 64,
            "models": validation["models"],
        },
    ]
    write_json(path / "comparison.json", validation)
    # Giữ kết quả Core khi phép cộng tiền gây sai số rất nhỏ quanh mức 100%.
    training_amount_recall = float(np.nextafter(1.0, np.inf))
    training["models"]["logistic"]["budgets"]["0.01"]["fraud_amount_recall"] = (
        training_amount_recall
    )
    write_json(path / "training-comparison.json", training)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    assert app.session_state.page == "Dashboard"
    assert app.sidebar.button[0].label == "Dashboard"
    assert any("<h1>Dashboard</h1>" in item.proto.body for item in app.get("html"))
    split = next(field for field in app.selectbox if field.label == "Evaluation set")
    assert split.value[0] == "validation"
    assert all(field.label != "Decision threshold" for field in app.slider)
    assert any("K = 2" in item.proto.body for item in app.get("html"))
    assert any("Performance by fold" in item.proto.body for item in app.get("html"))
    assert len(app.get("plotly_chart")) == 3
    rank = app.dataframe[0].value.set_index("Version")
    model = validation["models"]["logistic"]
    assert rank.loc["fixture-logistic", "AP"] == model["average_precision"]
    assert (
        rank.loc["fixture-logistic", "Fraud Amount Recall@K"]
        == model["budgets"]["0.005"]["fraud_amount_recall"]
    )
    alerts = app.dataframe[1].value.set_index("Version")
    assert alerts.loc["fixture-logistic", "Threshold"] == repr(model["threshold"])
    assert alerts.loc["fixture-logistic", "Alerts"] == model["n_alerts"]

    app.radio(key="comparison_budget").set_value(0.01).run()
    app.selectbox(key="comparison_metric").set_value("Recall@K").run()
    assert any("K = 4" in item.proto.body for item in app.get("html"))
    rank = app.dataframe[0].value
    assert rank["Recall@K"].is_monotonic_decreasing
    assert rank.iloc[0]["Recall@K"] == model["budgets"]["0.01"]["recall"]
    app.multiselect[0].set_value(["fixture-dummy"]).run()
    assert app.dataframe[0].value["Version"].tolist() == ["fixture-dummy"]

    next(field for field in app.selectbox if field.label == "Evaluation set").set_value(
        ("train", training["manifest_sha256"])
    ).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    assert any("K = 6" in item.proto.body for item in app.get("html"))
    training_rank = app.dataframe[0].value.set_index("Version")
    assert (
        training_rank.loc["fixture-logistic", "Fraud Amount Recall@K"]
        == training_amount_recall
    )


def test_older_reports_show_explicit_curve_empty_state(experiment):
    create, _ = experiment
    create("older", with_curve=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state.page = "Model Comparison"
    app.run()
    assert not app.exception and not app.error
    assert app.session_state.page == "Dashboard"
    assert len(app.get("plotly_chart")) == 1
    assert any("curves unavailable" in item.proto.body for item in app.get("html"))
