"""Bounded team development comparisons, with identity and paired AP uncertainty."""

import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.core import BUDGETS, at_k, budget_count
from src.evaluation.development_folds import plan_development_folds
from src.features.team_ablation import ARM_NAMES, feature_arms


def _identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _estimator(name, features, categorical, seed):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    categories = list(categorical)
    numeric = [column for column in features.columns if column not in categories]
    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                ),
                numeric,
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                        keep_empty_features=True,
                    ),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                categories,
            ),
        ]
    )
    return make_pipeline(
        preprocess, LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    )


def _ranking(rows):
    labels, scores, amounts, ids = (
        rows[key].to_numpy() for key in ("label", "score", "amount", "transaction_id")
    )
    return {
        "rows": len(rows),
        "fraud_cases": int(labels.sum()),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "budgets": {
            str(k): at_k(labels, scores, amounts, ids, budget_count(len(rows), k))
            for k in BUDGETS
        },
    }


def _scores(catalog, fold, frame, arms, seed):
    groups = []
    cohort = frame.iloc[fold.evaluation]
    identity = _identity(
        {
            "manifest": catalog.sha256,
            "evaluation_ids": cohort["transaction_id"].tolist(),
        }
    )
    partition = _identity(
        {
            "manifest": catalog.sha256,
            "evaluation_cohort": identity,
            "fit_ids": frame["transaction_id"].iloc[fold.fit].tolist(),
            "validation_ids": frame["transaction_id"].iloc[fold.validation].tolist(),
            "boundaries": fold.boundaries,
        }
    )
    fit = fold.fit
    for model, arm in [("dummy", "native"), *(("logistic", arm) for arm in arms)]:
        features = arms[arm]
        model_impl = _estimator(model, features, catalog.categorical, seed)
        model_impl.fit(features.iloc[fit], frame["is_fraud"].iloc[fit])
        config = {"model": model.upper(), "arm": arm, "seed": seed}
        if model == "logistic":
            config.update(
                C=1.0,
                max_iter=500,
                imputation="train_median_or_zero",
                categorical="train_one_hot_unknown_ignore",
            )
        else:
            config["strategy"] = "prior"
        groups.append(
            pd.DataFrame(
                {
                    "dataset": catalog.dataset,
                    "protocol": catalog.protocol,
                    "manifest_sha256": catalog.sha256,
                    "source_revision": catalog.source_revision,
                    "cohort_sha256": identity,
                    "partition_sha256": partition,
                    "evaluation_position": np.arange(len(cohort)),
                    "fold": fold.name,
                    "seed": seed,
                    "configuration_sha256": _identity(config),
                    "configuration": json.dumps(config, sort_keys=True),
                    "arm": arm,
                    "model": model,
                    "score_kind": "uncalibrated_priority",
                    "evaluation_scope": "development_only",
                    "transaction_id": cohort["transaction_id"].to_numpy(),
                    "label": cohort["is_fraud"].to_numpy(),
                    "amount": cohort["amount"].to_numpy(),
                    "score": model_impl.predict_proba(features.iloc[fold.evaluation])[
                        :, 1
                    ],
                }
            )
        )
    return groups


def paired_ap(left, right, *, draws, block_rows, seed):
    if (
        type(draws) is not int
        or draws < 1
        or type(block_rows) is not int
        or block_rows < 1
    ):
        raise ValueError("Use explicit positive bootstrap draws and block size")
    keys = ["fold", "transaction_id"]
    join_meta = [
        "cohort_sha256",
        "partition_sha256",
        "evaluation_position",
        "label",
        "amount",
        "dataset",
        "protocol",
        "manifest_sha256",
        "source_revision",
        "seed",
        "evaluation_scope",
    ]
    for records in (left, right):
        if not {"partition_sha256", "evaluation_position"} <= set(records.columns):
            raise ValueError("Paired analysis requires v2 partition and order evidence")
        if (
            records["configuration_sha256"].nunique(dropna=False) != 1
            or records["manifest_sha256"].nunique(dropna=False) != 1
        ):
            raise ValueError("Each side must have one configuration and manifest")
    aligned = left.merge(
        right,
        on=keys,
        suffixes=("_left", "_right"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    if (
        aligned.empty
        or not aligned["_merge"].eq("both").all()
        or not aligned["evaluation_scope_left"].eq("development_only").all()
        or not all(
            aligned[f"{k}_left"].eq(aligned[f"{k}_right"]).all() for k in join_meta
        )
    ):
        raise ValueError(
            "Comparisons require identical development transactions and labels"
        )
    aligned = aligned.sort_values(
        ["fold", "evaluation_position_left"], ignore_index=True
    )
    for _, group in aligned.groupby("fold", sort=False):
        manifest = group["manifest_sha256_left"].iat[0]
        digest = _identity(
            {"manifest": manifest, "evaluation_ids": group["transaction_id"].tolist()}
        )
        if (
            not np.array_equal(group["evaluation_position_left"], np.arange(len(group)))
            or not group["cohort_sha256_left"].eq(digest).all()
            or group["partition_sha256_left"].nunique(dropna=False) != 1
        ):
            raise ValueError(
                "Comparisons require complete, identical development partitions"
            )
        if block_rows >= len(group):
            raise ValueError(
                "Bootstrap block size must be smaller than each evaluated fold"
            )
    labels, a, b = (
        aligned[key].to_numpy() for key in ("label_left", "score_left", "score_right")
    )
    if len(np.unique(labels)) != 2:
        raise ValueError("Paired AP requires both classes")
    if aligned["dataset_left"].eq("s6e11").any() and block_rows != 1:
        raise ValueError(
            "S6E11 bootstrap uses individual pairs without temporal blocks"
        )
    rng = np.random.default_rng(seed)
    fold_positions = tuple(aligned.groupby("fold", sort=False).indices.values())
    samples = []
    for _ in range(draws):
        positions = []
        for fold in fold_positions:
            width = min(block_rows, len(fold))
            starts = rng.integers(
                0, len(fold) - width + 1, size=(len(fold) + width - 1) // width
            )
            positions.append(
                fold[(starts[:, None] + np.arange(width)).ravel()[: len(fold)]]
            )
        ids = np.concatenate(positions)
        if len(np.unique(labels[ids])) == 2:
            samples.append(
                float(
                    average_precision_score(labels[ids], b[ids])
                    - average_precision_score(labels[ids], a[ids])
                )
            )
    return {
        "rows": len(labels),
        "fold_ap_delta": {
            name: float(
                average_precision_score(labels[ids], b[ids])
                - average_precision_score(labels[ids], a[ids])
            )
            for name, ids in aligned.groupby("fold", sort=False).indices.items()
        },
        "seed": seed,
        "block_rows": block_rows,
        "draws": draws,
        "usable_draws": len(samples),
        "method": "paired moving blocks within development fold",
        "ap_delta": float(
            average_precision_score(labels, b) - average_precision_score(labels, a)
        ),
        "percentile_95": np.percentile(samples, [2.5, 97.5]).tolist()
        if samples
        else None,
    }


def run_development(
    catalog, *, seed, draws, block_rows, end=None, as_of=None, ulb_hours=3, ulb_gap=0
):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use an explicit 32-bit integer seed")
    if catalog.dataset == "cardhistory-fraud":
        raise ValueError("CardHistory needs an approved, audited entity-aware protocol")
    if (
        type(draws) is not int
        or draws < 1
        or type(block_rows) is not int
        or block_rows < 1
    ):
        raise ValueError("Use explicit positive bootstrap draws and block size")
    if catalog.dataset == "s6e11" and block_rows != 1:
        raise ValueError(
            "S6E11 bootstrap uses individual pairs without temporal blocks"
        )
    train, validation = catalog.read_pair()
    frame = pd.concat([train, validation], ignore_index=True)
    if catalog.dataset not in ("s6e11", "cardhistory-fraud"):
        frame = frame.sort_values(
            ["time_seconds", "transaction_id"], kind="stable", ignore_index=True
        )
    folds = plan_development_folds(
        frame,
        catalog.dataset,
        seed=seed,
        end=end,
        as_of=as_of,
        development_end=catalog.development_end,
        ulb_hours=ulb_hours,
        ulb_gap=ulb_gap,
    )
    arms = feature_arms(frame, catalog.dataset, catalog.numeric, catalog.categorical)
    report = {
        "schema_version": 2,
        "scope": "development_only",
        "dataset": catalog.dataset,
        "protocol": catalog.protocol,
        "manifest_sha256": catalog.sha256,
        "source_revision": catalog.source_revision,
        "seed": seed,
        "evaluated_final_holdout": False,
        "label_time": "retrospective labels; chronological maturity is simulated",
        "unavailable_arms": [name for name in ARM_NAMES if name not in arms],
        "folds": [],
        "pooled": {},
        "paired_ap": {},
    }
    results = []
    for fold in folds:
        entry = {
            "fold": fold.name,
            "fit_rows": len(fold.fit),
            "validation_rows": len(fold.validation),
            "evaluation_rows": len(fold.evaluation),
            "boundaries": fold.boundaries,
            "infeasible": fold.issue,
        }
        if fold.issue is None:
            groups = _scores(catalog, fold, frame, arms, seed)
            entry["cohort_sha256"] = groups[0]["cohort_sha256"].iat[0]
            entry["partition_sha256"] = groups[0]["partition_sha256"].iat[0]
            entry["configurations"] = {
                f"{g['model'].iat[0]}/{g['arm'].iat[0]}": _ranking(g) for g in groups
            }
            results.extend(groups)
        report["folds"].append(entry)
    if not results:
        return report, pd.DataFrame()
    scores = pd.concat(results, ignore_index=True)
    grouped = dict(tuple(scores.groupby(["model", "arm"], sort=False)))
    for (model, arm), group in grouped.items():
        report["pooled"][f"{model}/{arm}"] = _ranking(group)
    for left, right in combinations(arms, 2):
        report["paired_ap"][f"{right} minus {left}"] = paired_ap(
            grouped["logistic", left],
            grouped["logistic", right],
            draws=draws,
            block_rows=block_rows,
            seed=seed,
        )
    return report, scores
