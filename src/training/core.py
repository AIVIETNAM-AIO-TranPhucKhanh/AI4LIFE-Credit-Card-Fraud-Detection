"""Fit dataset-specific candidates and promote a validation-selected model locally."""

import hashlib
import json
import platform
import re
import tempfile
import warnings
from importlib import metadata as packages
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation.core import evaluate, select_threshold
from src.evaluation.report_contract import scored_model
from src.features.native import (
    CATEGORICAL,
    RAW_FIELDS,
    SPARKOV_COLD_PROFILE,
    SPARKOV_HISTORY_PROFILE,
    FeatureSession,
    transaction_ids,
)
from src.models.anomaly import GenuineIsolationForest
from src.models.lightgbm_input import category_frame
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.catalog import load_catalog_development
from src.preprocessing.development import load_development

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config/core-models.json"
AMOUNT_FIELDS = {"ulb": "Amount", "sparkov": "amt", "ieee-cis": "TransactionAmt"}
DEFAULT_CANDIDATES = ("dummy", "logistic", "catboost", "isolation_forest")
CANDIDATES = (*DEFAULT_CANDIDATES, "lightgbm")
SCORE_SEMANTICS = (
    "Higher values indicate higher manual-review priority; scores are uncalibrated."
)
SELECTION = "Maximum validation AP, then Recall@0.5%, then predeclared candidate order."


def environment(extra_packages=()):
    names = (
        "catboost",
        "joblib",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "threadpoolctl",
        *extra_packages,
    )
    versions = {}
    for name in names:
        try:
            versions[name] = packages.version(name)
        except packages.PackageNotFoundError:
            if name != "xgboost":
                raise
            versions["xgboost-cpu"] = packages.version("xgboost-cpu")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }


def make_model(name, feature_names, categorical, config):
    """Build an unfitted model on this profile. Fitted encoders travel in its bundle."""
    if name not in CANDIDATES:
        raise ValueError(f"Unknown model {name}")
    options = config[name]
    seed = config["seed"]
    if name == "dummy":
        return DummyClassifier(random_state=seed, **options)
    if name == "catboost":
        return CatBoostClassifier(
            random_seed=seed,
            thread_count=config["threads"],
            cat_features=list(categorical),
            allow_writing_files=False,
            verbose=False,
            **options,
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        adapter = FunctionTransformer(
            category_frame,
            kw_args={"categorical": list(categorical)},
            feature_names_out="one-to-one",
        )
        classifier = LGBMClassifier(
            random_state=seed, n_jobs=config["threads"], **options
        )
        return Pipeline([("categorical", adapter), ("classifier", classifier)])
    numeric = [field for field in feature_names if field not in categorical]
    transforms = [("scaled", StandardScaler(), numeric)]
    if categorical:
        transforms.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(categorical))
        )
    if name == "isolation_forest":
        forest_options = {**options, "random_state": seed, "n_jobs": config["threads"]}
        return GenuineIsolationForest(ColumnTransformer(transforms), forest_options)
    return Pipeline(
        [
            ("transform", ColumnTransformer(transforms)),
            ("classifier", LogisticRegression(random_state=seed, **options)),
        ]
    )


def latency(model, features):
    """Warm, estimator-only wall time on a single row and a fixed-size batch."""
    result = {}
    for name, count, repeats in (("single", 1, 30), ("batch", 256, 12)):
        batch = features.iloc[:count]
        risk_scores(model, batch)
        timings = []
        for _ in range(repeats):
            start = perf_counter()
            risk_scores(model, batch)
            timings.append((perf_counter() - start) * 1000)
        result[name] = {
            "rows": len(batch),
            "repeats": repeats,
            "p95_call_ms": float(np.percentile(timings, 95)),
        }
    return result


def write_new_json(path, value):
    """Công bố JSON hoàn chỉnh mà không ghi đè báo cáo đã có."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".report-") as stage:
        temp_path = Path(stage) / "report.json"
        with temp_path.open("w", encoding="utf-8") as tmp:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
        # Đóng tệp tạm trước khi tạo liên kết và dọn thư mục trên Windows.
        path.hardlink_to(temp_path)


def train(
    dataset,
    path,
    run_id,
    registry_root,
    reports_root,
    models=DEFAULT_CANDIDATES,
    config_path=DEFAULT_CONFIG,
    *,
    cold=False,
    catalog_sha256=None,
    report_training=False,
):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,65}", run_id):
        raise ValueError(
            "Use 1 to 66 letters, digits, dots, dashes or underscores for run ID"
        )
    if (
        not models
        or len(set(models)) != len(models)
        or not set(models) <= set(CANDIDATES)
    ):
        raise ValueError("Select distinct supported candidates")
    if cold and dataset != "sparkov":
        raise ValueError("The cold profile applies only to Sparkov")
    profile = f"{dataset}-native-v1"
    if dataset == "sparkov":
        profile = SPARKOV_COLD_PROFILE if cold else SPARKOV_HISTORY_PROFILE
    context = (
        "independent transactions"
        if cold
        else "continuous history from training"
        if dataset == "sparkov"
        else "native validation"
    )
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    registry = Registry(Path(registry_root))
    registry.require_writable(dataset)
    run = Path(reports_root) / dataset / run_id
    cohort = (
        load_catalog_development(dataset, path, catalog_sha256)
        if catalog_sha256 is not None
        else load_development(dataset, Path(path))
    )
    train_raw, valid_raw, y_train, y_valid, manifest = cohort
    for labels in (y_train, y_valid):
        if not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError(
                "Candidate comparison needs both classes on train and validation"
            )
    # Dùng thư mục mới để giữ riêng báo cáo của từng lượt chạy hợp lệ.
    run.mkdir(parents=True, exist_ok=False)
    write_new_json(run / "data-manifest.json", manifest)
    session = FeatureSession(dataset, sparkov_history=not cold)
    X = session.transform(train_raw)
    if report_training:
        train_ids = transaction_ids(dataset, train_raw)
        train_amount = train_raw[AMOUNT_FIELDS[dataset]].to_numpy()
    del train_raw
    X_valid = session.transform(valid_raw)
    del session
    names = list(X.columns)
    if list(X_valid.columns) != names:
        raise ValueError("Training and validation feature order differs")
    ids = transaction_ids(dataset, valid_raw)
    amount = valid_raw[AMOUNT_FIELDS[dataset]].to_numpy()
    del valid_raw
    versions = environment(("lightgbm",) if "lightgbm" in models else ())
    comparison = {}
    training_comparison = {}
    with threadpool_limits(limits=config["threads"]):
        for name in models:
            estimator = make_model(name, names, CATEGORICAL[dataset], config)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                start = perf_counter()
                estimator.fit(X, y_train)
                seconds = perf_counter() - start
                scores = risk_scores(estimator, X_valid)
            threshold = float(select_threshold(scores, config["operating_budget"]))
            evaluation = evaluate(
                y_valid, scores, amount, ids, threshold, include_curve=True
            )
            evaluation.update(
                cohort=manifest.get("validation_cohort", "full"),
                context=context,
                operating_budget=config["operating_budget"],
            )
            evaluation["estimator_latency"] = latency(estimator, X_valid)
            evaluation["fit_seconds"] = seconds
            evaluation["fit_warnings"] = sorted(
                {str(item.message) for item in captured}
            )
            version = f"{run_id}-{name}"
            bundle = {
                "dataset": dataset,
                "feature_profile": profile,
                "schema_version": "1",
                "model_name": name,
                "model_version": version,
                "feature_names": names,
                "raw_fields": list(RAW_FIELDS[dataset]),
                "score_semantics": SCORE_SEMANTICS,
                "threshold": threshold,
                "evaluation": evaluation,
                "training_config": config,
                "data_fingerprint": manifest["source_sha256"],
                "environment": versions,
            }
            if catalog_sha256 is not None:
                bundle["catalog_sha256"] = manifest["catalog_sha256"]
            published = registry.publish(bundle, estimator)
            comparison[name] = scored_model(published, evaluation)
            write_new_json(run / f"{name}.json", comparison[name])
            if report_training:
                in_sample = evaluate(
                    y_train,
                    risk_scores(estimator, X),
                    train_amount,
                    train_ids,
                    threshold,
                    include_curve=True,
                )
                in_sample.update(cohort="full", context="in-sample training")
                training_comparison[name] = scored_model(published, in_sample)
            print(
                f"{dataset}/{name} AP={evaluation['average_precision']:.6f} "
                f"fit={seconds:.2f}s",
                flush=True,
            )
    winner = max(
        models,
        key=lambda m: (
            comparison[m]["average_precision"],
            comparison[m]["budgets"]["0.005"]["recall"],
            -CANDIDATES.index(m),
        ),
    )
    summary = {
        "dataset": dataset,
        "run_id": run_id,
        "feature_profile": profile,
        "evaluation_split": "validation",
        "holdout": "not scored",
        "selection": SELECTION,
        "tiebreak_order": [name for name in CANDIDATES if name in models],
        "winner": winner,
        "models": comparison,
        "manifest_sha256": hashlib.sha256(
            (run / "data-manifest.json").read_bytes()
        ).hexdigest(),
        "config": config,
        "environment": versions,
    }
    if report_training:
        training_summary = {
            key: summary[key]
            for key in (
                "dataset",
                "run_id",
                "feature_profile",
                "holdout",
                "manifest_sha256",
            )
        }
        training_summary.update(evaluation_split="train", models=training_comparison)
        write_new_json(run / "training-comparison.json", training_summary)
    write_new_json(run / "comparison.json", summary)
    registry.set_default(dataset, comparison[winner]["model_version"])
    return summary
