"""Equal-size, two-origin family comparison supplementary to full-data diagnostics."""

import json
import sys
from time import perf_counter

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from research.optimization.common import (
    BASE,
    PROFILES,
    REPO_ROOT,
    ROOT,
    cohorts,
    cut,
    save,
    source_path,
)
from src.features.native import CATEGORICAL, transaction_ids
from src.models.research import build_candidate, fit_candidate
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development, ulb_overlap


def run(profile):
    config = json.loads(
        (REPO_ROOT / "config/optimization-grid-r1.json").read_text(encoding="utf-8")
    )
    ds, _, clock = PROFILES[profile]
    d = cohorts(profile)
    raw, *_ = load_development(ds, source_path(ds))
    folder = ROOT / "forward-grid" / profile
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for frac, end in config["fractions"]:
        a, b = cut(raw[clock], frac), cut(raw[clock], end)
        ids = np.sort(
            np.random.default_rng(42).choice(
                a, min(a, config["training_row_cap"]), replace=False
            )
        )
        X = d.train.iloc[ids]
        y = d.y_train[ids]
        mask = (
            np.ones(b - a, bool)
            if ds != "ulb"
            else ~ulb_overlap(raw.iloc[:a], raw.iloc[a:b])
        )
        T = d.train.iloc[a:b].loc[mask]
        labels = d.y_train[a:b][mask]
        keys = np.asarray(transaction_ids(ds, raw.iloc[a:b].loc[mask])).astype(str)
        for name, choices in {**BASE["families"], "dummy": [{}]}.items():
            for i, opts in enumerate(choices):
                start = perf_counter()
                if name == "dummy":
                    model = DummyClassifier(strategy="prior").fit(X, y)
                else:
                    model = build_candidate(name, X, CATEGORICAL[ds], y, BASE, opts)
                    fit_candidate(name, model, X, y)
                s = risk_scores(model, T)
                k = len(s) // 200
                chosen = np.lexsort((keys, -s))[:k]
                ap = float(average_precision_score(labels, s))
                rec = float(labels[chosen].sum() / labels.sum())
                row = {
                    "profile": profile,
                    "model": name,
                    "option": i,
                    "origin": frac,
                    "rows": len(y),
                    "tune_rows": len(s),
                    "ap": ap,
                    "recall": rec,
                    "precision": float(labels[chosen].mean()),
                    "objective": 0.7 * ap + 0.3 * rec,
                    "seconds": perf_counter() - start,
                }
                rows.append(row)
                save(folder / f"{a}-{name}-{i}.json", row)
    save(folder / "all.json", rows)


if __name__ == "__main__":
    with threadpool_limits(4):
        run(sys.argv[1])
