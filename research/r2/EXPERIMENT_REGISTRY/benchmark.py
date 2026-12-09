"""Matched, time-separated development ablations with two prespecified tree configurations."""

import hashlib
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from metrics import RATES, cutoff, report
from r2_io import (
    HERE,
    PREREG,
    PRIVATE,
    atomic_json,
    checkpoint,
    digest,
    read,
    verify_checkpoint,
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

try:
    import resource
except ImportError:  # Windows has no resource module; the field is then null.
    resource = None

from src.features.native import HISTORY_NAMES
from src.models.calibration import log_odds

SEED = 23127
NATIVE = ["amt", "log_amount", "category", "is_online"]
TEMPORAL = NATIVE + ["hour", "day_of_week", "is_night"]
FEATURES = {
    "native": NATIVE,
    "temporal": TEMPORAL,
    "behavioral": TEMPORAL + HISTORY_NAMES,
}
STARTS = pd.date_range("2020-05-24", periods=4, freq="7D")


def get_roles(frame, t):
    cfg = read(PREREG)
    split = {}
    for k, (a, b) in cfg["roles_relative_days_to_eval_start"].items():
        if not k.startswith("gap"):
            start = t + pd.Timedelta(days=a)
            end = t + pd.Timedelta(days=b)
            split[k] = frame.loc[(frame.time >= start) & (frame.time < end)]
    last = split["train"].time.max().normalize() + pd.Timedelta(days=1)
    split["inner_fit"] = split["train"][
        split["train"].time < last - pd.Timedelta(days=21)
    ]
    split["inner_tune"] = split["train"][
        split["train"].time >= last - pd.Timedelta(days=14)
    ]
    for a, b in [
        ("train", "calibration"),
        ("calibration", "policy"),
        ("policy", "eval"),
        ("inner_fit", "inner_tune"),
    ]:
        assert split[a].time.max() + pd.Timedelta(days=7) < split[b].time.min()
    meta = {}
    for k, f in split.items():
        if not len(f) or f.y.nunique() != 2:
            raise ValueError(f"infeasible role {k}: {len(f)} rows")
        assert f.id.is_unique and f.time.is_monotonic_increasing
        meta[k] = {
            "rows": len(f),
            "fraud": int(f.y.sum()),
            "first_time": str(f.time.iat[0]),
            "last_time": str(f.time.iat[-1]),
            "ordered_ids_sha256": hashlib.sha256("\n".join(f.id).encode()).hexdigest(),
        }
    return split, meta


def configure_tree(frame, features, leaves):
    cats = sorted(frame.category.unique())
    x = frame[features].copy()
    x["category"] = pd.Categorical(x["category"], categories=cats)
    model = LGBMClassifier(
        n_estimators=90,
        learning_rate=0.08,
        min_child_samples=50,
        num_leaves=leaves,
        random_state=SEED,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(x, frame.y, categorical_feature=["category"])

    def predict(frame):
        x = frame[features].copy()
        x["category"] = pd.Categorical(x["category"], categories=cats)
        return model.predict_proba(x)[:, 1]

    return predict


def logistic(frame, features):
    numeric = [f for f in features if f != "category"]
    pre = ColumnTransformer(
        [
            ("scale", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ]
    )
    model = make_pipeline(pre, LogisticRegression(C=1, max_iter=400, random_state=SEED))
    model.fit(frame[features], frame.y)
    if model[-1].n_iter_.max() >= 400:
        raise ValueError("logistic did not converge")
    return lambda x: model.predict_proba(x[features])[:, 1]


def evaluate(name, predict, roles, vectors, output, calibrate=True):
    if calibrate:
        y = roles["calibration"].y
        cal = LogisticRegression(C=1, max_iter=400, random_state=SEED).fit(
            log_odds(predict(roles["calibration"])), y
        )

        def predict_cal(x):
            return cal.predict_proba(log_odds(predict(x)))[:, 1]
    else:
        predict_cal = predict
    op = roles["policy"]
    ev = roles["eval"]
    g = predict_cal(op)[op.y.to_numpy() == 0]
    t = {str(r): cutoff(g, r) for r in RATES}
    scores = predict_cal(ev)
    m = report(ev.y, scores, ev.amt, ev.id, t)
    vectors[name] = scores
    output[name] = m


def run_fold(frame, fold, t):
    cp = f"R2-01{fold}-FOLD"
    if (HERE / (cp + ".json")).exists():
        value = verify_checkpoint(cp)
        if value["runner_sha256"] != digest(Path(__file__)) or value[
            "metrics_sha256"
        ] != digest(Path(__file__).with_name("metrics.py")):
            raise ValueError("implementation changed, use new experiment version")
        return
    start = time.perf_counter()
    roles, meta = get_roles(frame, t)
    tr = roles["train"]
    ev = roles["eval"]
    out = {}
    tuning = {}
    costs = {}
    vectors = ev[["id", "time", "y", "amt"]].copy()
    mean = float(tr.y.mean())
    evaluate(
        "dummy.native", lambda x: np.full(len(x), mean), roles, vectors, out, False
    )
    for family, features in FEATURES.items():
        run_start = time.perf_counter()
        pred = logistic(tr, features)
        evaluate("logistic." + family, pred, roles, vectors, out)
        costs["logistic." + family] = time.perf_counter() - run_start
        trials = {}
        for leaves in [15, 31]:
            trial_start = time.perf_counter()
            op = configure_tree(roles["inner_fit"], features, leaves)
            ap = average_precision_score(roles["inner_tune"].y, op(roles["inner_tune"]))
            trials[str(leaves)] = {
                "ap": float(ap),
                "wall_seconds": time.perf_counter() - trial_start,
            }
        best = 31 if trials["31"]["ap"] - trials["15"]["ap"] > 0.002 else 15
        for label, leaves in [("fixed15", 15), ("tuned", best)]:
            name = "lgbm." + label + "." + family
            if label == "tuned" and best == 15:
                old = "lgbm.fixed15." + family
                vectors[name] = vectors[old]
                out[name] = out[old]
                costs[name] = 0
            else:
                train_start = time.perf_counter()
                pred = configure_tree(tr, features, leaves)
                evaluate(name, pred, roles, vectors, out)
                costs[name] = time.perf_counter() - train_start
        tuning[family] = {"trials": trials, "selected": best}
    file = PRIVATE / f"fold{fold}-scores.parquet"
    temp = file.with_suffix(".partial")
    vectors.to_parquet(temp, index=False)
    os.replace(temp, file)
    result = HERE / f"fold{fold}-results.json"
    atomic_json(
        result,
        {
            "fold": fold,
            "eval_start": str(t),
            "roles": meta,
            "tuning": tuning,
            "configs": {
                "features": FEATURES,
                "seed": SEED,
                "protocol": read(PREREG)["protocol_id"],
            },
            "models": out,
            "fit_eval_wall_seconds": costs,
            "whole_fold_wall_seconds": time.perf_counter() - start,
            "process_peak_rss_bytes_macos": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if resource is not None
                else None
            ),
        },
    )
    checkpoint(
        cp,
        [file, result],
        fold=fold,
        models=list(out),
        runner_sha256=digest(Path(__file__)),
        metrics_sha256=digest(Path(__file__).with_name("metrics.py")),
        python=platform.python_version(),
    )
    print(
        "verified fold",
        fold,
        "elapsed seconds",
        round(time.perf_counter() - start, 1),
        flush=True,
    )


def main():
    verify_checkpoint("R2-001-FEATURES")
    frame = pd.read_parquet(PRIVATE / "sparkov-development.parquet")
    for fold, t in enumerate(STARTS, 1):
        run_fold(frame, fold, t)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
