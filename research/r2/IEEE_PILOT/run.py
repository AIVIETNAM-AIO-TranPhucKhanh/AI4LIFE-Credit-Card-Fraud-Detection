"""Matched IEEE-CIS research pilot. Only the historical train_transaction development prefix is parsed."""

import hashlib
import json
import sys
import time
import warnings
from datetime import UTC, datetime
from itertools import islice, pairwise
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
sys.path.insert(0, str(SOURCE / "EXPERIMENT_REGISTRY"))
from metrics import cutoff, report
from r2_io import FREEZE, HERE, required_path

W = required_path("AI4LIFE_R2_IEEE_CODE", kind="directory")
sys.path.insert(0, str(W))
from src.features import ieee_native as native

OUTPUT = HERE.parent / "IEEE_PILOT"
P = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
DAY = 86400
PRIVATE = OUTPUT / "private"
RESULT = OUTPUT / "trials"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def cohort(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def load():
    archive = required_path("AI4LIFE_R2_IEEE_ARCHIVE", kind="file")
    if sha(archive) != P["archive_sha256"]:
        raise ValueError("Archive identity")
    with ZipFile(archive) as z, z.open(P["member"]) as lines, TemporaryFile() as pre:
        for line in islice(lines, P["development_prefix_rows"] + 1):
            pre.write(line)
        pre.seek(0)
        frame = pd.read_csv(
            pre,
            usecols=[*native.RAW, "isFraud"],
            dtype=dict.fromkeys(native.CATEGORICAL + [native.KEY], "string"),
            keep_default_na=False,
            low_memory=False,
        )
    t = frame[native.CLOCK]
    assert (
        len(t) == 501959
        and t.is_monotonic_increasing
        and t.max() < P["holdout_start_time"]
    )
    assert frame[native.KEY].is_unique and frame.isFraud.isin([0, 1]).all()
    manifest = (
        FREEZE
        / "payload/repo/experiments/optimization-r1/decisions/ieee-cis/manifest.json"
    )
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert int(frame.iloc[: m["train_rows"]].isFraud.sum()) == m["train_fraud"]
    assert int(frame.iloc[m["train_rows"] :].isFraud.sum()) == m["validation_fraud"]
    assert t.iloc[m["train_rows"]] == m["validation_start_time"]
    return frame


def derived(raw):
    base = native.features(raw).copy()
    for side in ("P", "R"):
        col = raw[side + "_emaildomain"].astype("string").fillna("").str.lower()
        base[side + "_last_component"] = (
            col.str.rsplit(".", n=1).str[-1].replace("", "missing")
        )
        base[side + "_components"] = np.where(
            col.eq(""), 0, col.str.count(r"\.") + 1
        ).astype("int16")
    p, r = raw.P_emaildomain.str.lower(), raw.R_emaildomain.str.lower()
    base["email_equal_observed"] = (p.ne("") & r.ne("") & p.eq(r)).astype("int8")
    base["email_observed_count"] = p.ne("").astype("int8") + r.ne("").astype("int8")
    base["measure_missing_count"] = base[[c + "_missing" for c in native.MEASURES]].sum(
        axis=1
    )
    a = base[native.AMOUNT].to_numpy()
    base["amount_subunit"] = np.rint((a - np.floor(a)) * 1000).astype("int16")
    return base


def slices(frame, start):
    clock = frame[native.CLOCK].to_numpy()

    def offset(day):
        return np.searchsorted(clock, day * DAY)

    fit_end = offset(start - 42)
    first = max(0, fit_end - 45000)
    fit_start = np.searchsorted(clock, clock[first])
    return [slice(fit_start, fit_end)] + [
        slice(offset(start + lo), offset(start + hi))
        for lo, hi in [(-35, -28), (-21, -14), (0, 7)]
    ]


def predict(groups, yfit, model, cats):
    if model == "CatBoost":
        est = CatBoostClassifier(
            iterations=100,
            depth=6,
            learning_rate=0.1,
            loss_function="Logloss",
            cat_features=cats,
            thread_count=2,
            random_seed=841,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        numeric = [c for c in groups[0] if c not in cats]
        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), numeric),
                (
                    "cat",
                    OneHotEncoder(
                        max_categories=32,
                        handle_unknown="infrequent_if_exist",
                        dtype=np.float32,
                    ),
                    cats,
                ),
            ],
            sparse_threshold=1,
        )
        train = prep.fit_transform(groups[0])
        groups = [train] + [prep.transform(g) for g in groups[1:]]
        est = (
            XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                tree_method="hist",
                n_jobs=2,
                random_state=841,
            )
            if model == "XGBoost"
            else MLPClassifier(
                hidden_layer_sizes=(32,),
                max_iter=15,
                batch_size=256,
                alpha=0.001,
                random_state=841,
            )
        )
    est.fit(groups[0], yfit)
    return [est.predict_proba(g)[:, 1].astype(float) for g in groups[1:]]


def logit(s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return np.log(s / (1 - s)).reshape(-1, 1)


def run():
    PRIVATE.mkdir(exist_ok=True, mode=0o700)
    RESULT.mkdir(exist_ok=True)
    frame = load()
    base_hashes = {
        x: sha(p)
        for x, p in {
            "protocol": OUTPUT / "protocol.json",
            "runner": Path(__file__),
            "metrics": SOURCE / "EXPERIMENT_REGISTRY/metrics.py",
            "native": Path(native.__file__),
        }.items()
    }
    begin = time.monotonic()
    for start in P["folds"]["eval_start_days"]:
        cuts = slices(frame, start)
        roles = [frame.iloc[c] for c in cuts]
        labels = [g.isFraud.to_numpy() for g in roles]
        role_info = [
            {
                "size": len(g),
                "fraud": int(y.sum()),
                "first_clock": int(g[native.CLOCK].min()),
                "last_clock": int(g[native.CLOCK].max()),
                "ids_sha256": cohort(g[native.KEY]),
            }
            for g, y in zip(roles, labels)
        ]
        assert all(np.bincount(y, minlength=2).min() >= 10 for y in labels)
        assert all(
            a["last_clock"] + 7 * DAY <= b["first_clock"]
            for a, b in pairwise(role_info)
        )
        expanded = [derived(g) for g in roles]
        assert len(expanded[0].columns) == 70
        for group in ["native", "derived"]:
            cols = (
                expanded[0].columns[:62] if group == "native" else expanded[0].columns
            )
            inputs = [g.loc[:, cols] for g in expanded]
            cats = [
                c
                for c in cols
                if c in native.CATEGORICAL or c.endswith("_last_component")
            ]
            for model in P["models"]:
                key = f"day{start}-{group}-{model}"
                rec = RESULT / (key + ".json")
                vec = PRIVATE / (key + ".npz")
                if rec.exists():
                    old = json.loads(rec.read_text(encoding="utf-8"))
                    if (
                        old["hashes"] != base_hashes
                        or old["roles"] != role_info
                        or old["score_file_sha256"] != sha(vec)
                    ):
                        raise ValueError("Completed trial provenance drift: " + key)
                    continue
                if time.monotonic() - begin > 1200:
                    raise RuntimeError("wall budget")
                t = time.monotonic()
                with warnings.catch_warnings(record=True) as msg:
                    warnings.simplefilter("always")
                    cal, pol, val = predict(inputs, labels[0], model, cats)
                platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=841).fit(
                    logit(cal), labels[1]
                )
                if float(platt.coef_[0, 0]) <= 0:
                    raise ValueError("Non-monotonic calibration")
                ppol = platt.predict_proba(logit(pol))[:, 1]
                pred = platt.predict_proba(logit(val))[:, 1]
                thresholds = {
                    str(r): cutoff(ppol[labels[2] == 0], r) for r in (0.001, 0.01, 0.05)
                }
                scores = report(
                    labels[3],
                    pred,
                    roles[3][native.AMOUNT],
                    roles[3][native.KEY],
                    thresholds,
                )
                tmp = PRIVATE / (key + ".partial.npz")
                np.savez_compressed(
                    tmp,
                    id=roles[3][native.KEY].to_numpy(dtype="int64"),
                    y=labels[3],
                    clock=roles[3][native.CLOCK].to_numpy(),
                    score=pred,
                )
                tmp.replace(vec)
                result = {
                    "id": key,
                    "completed": datetime.now(UTC).isoformat(),
                    "hashes": base_hashes,
                    "roles": role_info,
                    "seed": 841,
                    "model": model,
                    "group": group,
                    "feature_count": len(cols),
                    "seconds": time.monotonic() - t,
                    "platt": [float(platt.coef_[0, 0]), float(platt.intercept_[0])],
                    "score_file_sha256": sha(vec),
                    "metrics": scores,
                    "warnings": sorted({str(x.message) for x in msg}),
                }
                put(rec, result)
                print(
                    key, round(scores["ap"], 5), round(result["seconds"], 2), flush=True
                )


if __name__ == "__main__":
    run()
