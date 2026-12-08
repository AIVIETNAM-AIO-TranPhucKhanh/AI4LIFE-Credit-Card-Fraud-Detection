"""Probability calibration and threshold policies evaluated on disjoint time blocks."""

import argparse
import hashlib
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from research.optimization.common import (
    BASELINE_REGISTRY,
    CONFIG,
    OLD,
    PROFILES,
    ROOT,
    cohorts,
    cut,
    save,
    source_path,
)
from src.evaluation.core import evaluate, select_threshold
from src.models.calibration import CalibratedEstimator, log_odds
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development


def reliability(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    out = []
    for i in np.unique(bins):
        mask = bins == i
        out.append(
            {
                "bin": int(i),
                "n": int(mask.sum()),
                "prediction": float(p[mask].mean()),
                "observed": float(y[mask].mean()),
            }
        )
    gap = sum(row["n"] * abs(row["observed"] - row["prediction"]) for row in out) / len(
        y
    )
    return {
        "brier": float(np.mean((y - p) ** 2)),
        "logloss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
        "ece": gap,
        "bins": out,
    }


def workload(y, s, t, amount):
    flag = s >= t
    pos = y == 1
    tp = int((flag & pos).sum())
    fp = int((flag & ~pos).sum())
    fn = int((~flag & pos).sum())
    tn = int((~flag & ~pos).sum())
    captured = float(amount[flag & pos].sum())
    return {
        "threshold": t,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "rate": float(flag.mean()),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (tn + fp) if tn + fp else None,
        "amount_captured": captured,
        "hypothetical_cost": float(5 * flag.sum() + amount[~flag & pos].sum()),
    }


def cdf(reference, score):
    return np.searchsorted(np.sort(reference), score, side="right") / len(reference)


def run(profile):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    dataset, _, clock = PROFILES[profile]
    folder = ROOT / "decisions" / profile
    folder.mkdir(parents=True, exist_ok=False)
    data = cohorts(profile)
    raw, valid, *_ = load_development(dataset, source_path(dataset))
    b = data.refit_stop
    c = cut(raw[clock], cfg["probability_calibration_end"])
    split = c - b
    assert (
        raw[clock].iat[b - 1]
        < raw[clock].iat[b]
        <= raw[clock].iat[c - 1]
        < raw[clock].iat[c]
        < valid[clock].iat[0]
    )
    save(
        folder / "manifest.json",
        {
            **data.manifest,
            "probability_rows": split,
            "policy_rows": len(raw) - c,
            "policy_start": str(raw[clock].iat[c]),
            "protocol_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        },
    )
    reg = Registry(OLD / "registry")
    rows = json.loads((OLD / profile / "comparison.json").read_text(encoding="utf-8"))[
        "models"
    ]
    scores = {}
    estimators = {}
    metadata = {}
    X = data.train.iloc[b:]
    V = data.valid
    y = data.y_valid
    amt = np.abs(data.amounts)
    for name, info in rows.items():
        meta, est = reg.load(dataset, info["model_version"])
        estimators[name] = est
        metadata[name] = meta
        scores[name] = (risk_scores(est, X), risk_scores(est, V))
        assert (
            hashlib.sha256(scores[name][1].astype("<f8").tobytes()).hexdigest()
            == info["validation_scores_sha256"]
        )
    dummy = DummyClassifier(strategy="prior").fit(data.train.iloc[:b], data.y_train[:b])
    scores["dummy"] = (risk_scores(dummy, X), risk_scores(dummy, V))
    if profile == "ulb":
        model = joblib.load(ROOT / "diagnostics/ulb/selected.joblib")
        estimators["lightgbm_ablation"] = model
        scores["lightgbm_ablation"] = (risk_scores(model, X), risk_scores(model, V))
    for sup, anomaly in [
        ("catboost", "isolation_forest"),
        ("catboost", "autoencoder"),
        ("mlp", "autoencoder"),
    ]:
        sr, sv = scores[sup]
        ar, av = scores[anomaly]
        scores[sup + "+" + anomaly] = (
            0.9 * cdf(sr[:split], sr) + 0.1 * cdf(ar[:split], ar),
            0.9 * cdf(sr[:split], sv) + 0.1 * cdf(ar[:split], av),
        )
    output = {}
    sectors = np.array_split(np.arange(len(y)), 4)
    for name, (hist, s) in scores.items():
        platt = LogisticRegression(C=1, max_iter=1000).fit(
            log_odds(hist[:split]), data.y_train[b:c]
        )
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            hist[:split], data.y_train[b:c]
        )
        joblib.dump((platt, iso), folder / (name + "-calibrators.joblib"), compress=3)
        cal = {}
        for method, op, q in [
            ("identity", hist[split:], s),
            (
                "platt",
                platt.predict_proba(log_odds(hist[split:]))[:, 1],
                platt.predict_proba(log_odds(s))[:, 1],
            ),
            ("isotonic", iso.predict(hist[split:]), iso.predict(s)),
        ]:
            policies = {
                str(budget): workload(y, q, select_threshold(op, budget), amt)
                for budget in cfg["budgets"]
            }
            cal[method] = {
                **reliability(y, q),
                "ap": float(average_precision_score(y, q)),
                "policies": policies,
            }
        t = cal["identity"]["policies"]["0.005"]["threshold"]
        ranking = evaluate(y, s, amt, data.ids, t)
        subgroups = {}
        segments = {f"time_{j}": ix for j, ix in enumerate(sectors)}
        amount_field = {
            "ulb": "Amount",
            "sparkov": "amt",
            "ieee-cis": "TransactionAmt",
        }[dataset]
        segments["large_amount"] = np.flatnonzero(
            amt >= np.quantile(raw[amount_field].to_numpy()[:b], 0.95)
        )
        for label, ix in segments.items():
            subgroups[label] = {
                **workload(y[ix], s[ix], t, amt[ix]),
                "rows": len(ix),
                "fraud": int(y[ix].sum()),
                "mean_score": float(s[ix].mean()),
                "ap": float(average_precision_score(y[ix], s[ix]))
                if y[ix].sum()
                else None,
            }
        errors = {
            lab: np.quantile(s[y == v], [0.1, 0.5, 0.9, 0.99]).tolist()
            for lab, v in [("genuine", 0), ("fraud", 1)]
        }
        output[name] = {
            "ranking": ranking,
            "calibration": cal,
            "subgroups": subgroups,
            "score_quantiles": errors,
        }
        if name == "autoencoder":
            est = estimators[name]
            from src.models.research import _dense_batch

            chosen = np.random.default_rng(42).choice(
                len(V), min(16000, len(V)), replace=False
            )
            enc = est.preprocessing.transform(V.iloc[chosen])
            batch = _dense_batch(enc, slice(None))
            rec = batch
            for W, bias in est.layers_[:-1]:
                rec = np.maximum(rec @ W + bias, 0)
            W, bias = est.layers_[-1]
            resid = (batch - (rec @ W + bias)) ** 2
            output[name]["reconstruction_groups"] = {
                key: {
                    str(label): float(resid[y[chosen] == label, sl].sum(axis=1).mean())
                    for label in (0, 1)
                }
                for key, sl in est.preprocessing.output_indices_.items()
                if sl.stop > sl.start
            }
        save(folder / (name + ".json"), output[name])
    # Prespecified serving examples: reuse the matching profile schema and keep separate registry.
    chosen = {
        "ulb": "random_forest",
        "sparkov-cold": "mlp",
        "sparkov-history": "xgboost",
        "ieee-cis": "catboost",
    }[profile]
    meta = dict(metadata[chosen])
    meta.pop("artifact_sha256", None)
    base_version = meta["model_version"]
    platt, _ = joblib.load(folder / (chosen + "-calibrators.joblib"))
    model = CalibratedEstimator(estimators[chosen], platt)
    q = risk_scores(model, V)
    threshold = output[chosen]["calibration"]["platt"]["policies"]["0.005"]["threshold"]
    meta.update(
        model_version=f"opt-r1-{profile}-platt",
        threshold=threshold,
        score_semantics="Platt probability estimate fitted on retrospective development labels.",
        training_config={
            **meta["training_config"],
            "parent_version": base_version,
            "calibration_end": str(raw[clock].iat[c]),
            "budget": 0.005,
        },
        evaluation={
            **evaluate(y, q, amt, data.ids, threshold),
            "context": "outer development, split calibration and policy",
            "cohort": profile,
            "operating_budget": 0.005,
        },
    )
    new = Registry(ROOT / "registry")
    new.publish(meta, model)
    _, loaded = new.load(dataset, meta["model_version"])
    np.testing.assert_array_equal(q, risk_scores(loaded, V))
    # Measure estimator + fitted transforms, feature construction and API as distinct paths.
    from scripts.benchmark_development import TestClient, create_app
    from src.features.native import RAW_FIELDS, SPARKOV_COLD_PROFILE, FeatureSession

    batch = valid.iloc[:256][RAW_FIELDS[dataset]]

    def prep():
        return FeatureSession(
            dataset, sparkov_history=PROFILES[profile][1] != SPARKOV_COLD_PROFILE
        ).transform(batch)

    def timing(f, rows, n=101):
        f()
        samples = []
        for _ in range(n):
            start = perf_counter()
            f()
            samples.append((perf_counter() - start) * 1000)
        return {
            "rows": rows,
            "samples": n,
            "p50": float(np.median(samples)),
            "p95": float(np.percentile(samples, 95)),
            "p99": float(np.percentile(samples, 99)),
            "rows_per_second": rows * 1000 / np.mean(samples),
        }

    with TestClient(create_app(new)) as client:
        body = {**data.request, "version": meta["model_version"]}

        def http():
            client.post("/predict", json=body).raise_for_status()

        lat = {
            "native_features_batch256": timing(prep, 256),
            "estimator_single": timing(lambda: risk_scores(loaded, V.iloc[:1]), 1),
            "estimator_batch256": timing(
                lambda: risk_scores(loaded, V.iloc[:256]), 256
            ),
            "in_process_http_single": timing(http, 1),
        }
    save(folder / "latency.json", lat)
    if profile == "sparkov-cold":
        frozen = Registry(BASELINE_REGISTRY)
        fm = next(
            m
            for m in frozen.list_models()
            if m["feature_profile"] == PROFILES[profile][1]
            and m["model_name"] == "catboost"
        )
        old = risk_scores(frozen.load(dataset, fm["model_version"])[1], V)
        blocks = np.arange(len(y)) // 4096
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(200):
            weights = np.bincount(
                rng.integers(0, blocks[-1] + 1, size=blocks[-1] + 1),
                minlength=blocks[-1] + 1,
            )[blocks]
            draws.append(
                average_precision_score(y, scores["mlp"][1], sample_weight=weights)
                - average_precision_score(y, old, sample_weight=weights)
            )
        save(
            folder / "paired-bootstrap.json",
            {
                "ap_difference": float(
                    average_precision_score(y, scores["mlp"][1])
                    - average_precision_score(y, old)
                ),
                "interval": np.percentile(draws, [2.5, 97.5]).tolist(),
                "block_rows": 4096,
                "draws": 200,
            },
        )
    save(folder / "summary.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    with threadpool_limits(4):
        run(parser.parse_args().profile)
