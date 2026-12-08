"""Controlled inner-window experiments. Only the ULB LightGBM winner is refitted."""

import argparse
import json
import warnings
from time import perf_counter

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from research.optimization.common import (
    BASE,
    CONFIG,
    PROFILES,
    ROOT,
    cohorts,
    cut,
    save,
    source_path,
)
from src.features.native import CATEGORICAL
from src.models.research import build_candidate, fit_candidate
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development, ulb_overlap


def lgb(variant, X, y):
    opts = dict(BASE["families"]["lightgbm"][1])
    weight = min(20, np.sqrt((len(y) - y.sum()) / y.sum()))
    overrides = {
        "reference": {},
        "unweighted": {"scale_pos_weight": 1},
        "leaf100": {"min_child_samples": 100},
        "l2": {"reg_lambda": 10},
        "bin63": {"max_bin": 63},
        "depth3": {"max_depth": 3, "num_leaves": 7},
        "slow": {"learning_rate": 0.015},
        "iterations40": {"n_estimators": 40},
        "unweighted_l2": {"scale_pos_weight": 1, "reg_lambda": 10},
        "sqrt_weight_l2": {"reg_lambda": 10, "scale_pos_weight": np.sqrt(weight)},
        "undersample": {},
        "oversample": {},
    }
    idx = np.arange(len(y))
    rng = np.random.default_rng(42)
    if variant == "undersample":
        idx = np.sort(
            np.r_[
                idx[y == 1],
                rng.choice(idx[y == 0], size=(y == 0).sum() // 4, replace=False),
            ]
        )
    if variant == "oversample":
        idx = np.sort(np.r_[idx, np.repeat(idx[y == 1], 3)])
    options = {**opts, "scale_pos_weight": weight, **overrides[variant]}
    return LGBMClassifier(
        n_jobs=4,
        random_state=42,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        **options,
    ).fit(X.iloc[idx], y[idx])


def train(name, variant, X, y, cats):
    cfg = dict(BASE)
    opts = dict(BASE["families"][name][0])
    if name == "lightgbm":
        return lgb(variant, X, y)
    if name == "isolation_forest":
        opts.update(
            {
                "larger_forest": {"n_estimators": 160},
                "samples2048": {"max_samples": 2048},
                "feature_half": {"max_features": 0.5},
            }.get(variant, {})
        )
        if variant == "amount_removed":
            X = X.drop(
                columns=[
                    k
                    for k in X
                    if k.lower() in {"amt", "transactionamt", "amount", "log_amount"}
                ]
            )
    if name == "autoencoder":
        opts.update(
            {
                "narrow": {"width": 24, "bottleneck": 4},
                "wide": {"width": 72, "bottleneck": 16},
            }.get(variant, {})
        )
    if variant.startswith("seed"):
        cfg["seed"] = int(variant[4:])
    if name == "mlp":
        opts = dict(BASE["families"]["mlp"][1])
    model = build_candidate(name, X, cats, y, cfg, opts)
    if variant == "no_clip":
        from src.models.research import bounded_preprocessor

        model.preprocessing = bounded_preprocessor(X.columns, cats, cfg, scale=True)
    target = np.zeros_like(y) if variant in ("mixed_reference", "contaminated") else y
    fit_candidate(name, model, X, target)
    return model


def run(profile):
    protocol = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = cohorts(profile)
    dataset, _, clock = PROFILES[profile]
    raw, valid, *_ = load_development(dataset, source_path(dataset))
    del valid
    trials = {
        "isolation_forest": protocol["if_trials"],
        "autoencoder": protocol["ae_trials"],
    }
    if profile == "ulb":
        trials["lightgbm"] = protocol["ulb_lgb_trials"]
    if profile == "sparkov-cold":
        trials["mlp"] = ["seed42", "seed77", "seed123"]
    folder = ROOT / "diagnostics" / profile
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    for fraction, end in protocol["fit_tune_folds"]:
        a, b = cut(raw[clock], fraction), cut(raw[clock], end)
        chosen = np.ones(b - a, dtype=bool)
        if dataset == "ulb":
            chosen = ~ulb_overlap(raw.iloc[:a], raw.iloc[a:b])
        X = data.train.iloc[:a]
        T = data.train.iloc[a:b].loc[chosen]
        y = data.y_train[:a]
        labels = data.y_train[a:b][chosen]
        ids = np.asarray(
            raw.iloc[a:b].loc[chosen][
                {
                    "ulb": "transaction_id",
                    "sparkov": "trans_num",
                    "ieee-cis": "TransactionID",
                }[dataset]
            ]
        ).astype(str)
        for name, variants in trials.items():
            for variant in variants:
                start = perf_counter()
                with warnings.catch_warnings(record=True) as captured:
                    estimator = train(name, variant, X, y, CATEGORICAL[dataset])
                    test = T
                    if variant == "amount_removed":
                        test = T.drop(
                            columns=[
                                k
                                for k in T
                                if k.lower()
                                in {"amt", "transactionamt", "amount", "log_amount"}
                            ]
                        )
                    s = risk_scores(estimator, test)
                k = len(s) // 200
                top = np.lexsort((ids, -s))[:k]
                ap = float(average_precision_score(labels, s))
                recall = float(labels[top].sum() / labels.sum())
                result = {
                    "profile": profile,
                    "model": name,
                    "variant": variant,
                    "fit_rows": a,
                    "tune_rows": len(s),
                    "fit_fraction": fraction,
                    "AP": ap,
                    "auc": float(roc_auc_score(labels, s)),
                    "recall_at_k": recall,
                    "precision_at_k": float(labels[top].mean()),
                    "objective": 0.7 * ap + 0.3 * recall,
                    "elapsed": perf_counter() - start,
                    "warnings": sorted({str(w.message) for w in captured}),
                    "score_quantiles": {
                        str(c): np.quantile(
                            s[labels == c], [0.1, 0.5, 0.9, 0.99]
                        ).tolist()
                        for c in (0, 1)
                    },
                }
                if name == "lightgbm":
                    result["reverse_ap"] = float(average_precision_score(labels, -s))
                    result["unique_scores"] = len(np.unique(s))
                    result["saturated"] = float(((s < 1e-12) | (s > 1 - 1e-12)).mean())
                    result["train_ap"] = float(
                        average_precision_score(y, risk_scores(estimator, X))
                    )
                results.append(result)
                save(folder / f"{a}-{name}-{variant}.json", result)
    if profile == "ulb":
        scores = {
            v: np.mean(
                [
                    r["objective"]
                    for r in results
                    if r["model"] == "lightgbm" and r["variant"] == v
                ]
            )
            for v in trials["lightgbm"]
        }
        best = max(scores, key=scores.get)
        estimator = lgb(
            best, data.train.iloc[: data.refit_stop], data.y_train[: data.refit_stop]
        )
        joblib.dump(estimator, folder / "selected.joblib", compress=3)
        save(folder / "selected.json", {"variant": best, "inner_objectives": scores})
    save(folder / "trials.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    with threadpool_limits(4):
        run(parser.parse_args().profile)
