"""Check ULB feature alignment and the progression of boosting on the later inner window."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from research.optimization.common import BASE, ROOT, cohorts, save
from research.optimization.diagnostics import lgb
from src.models.research import build_candidate
from src.models.scoring import risk_scores


def run():
    d = cohorts("ulb")
    a, b = d.fit_stop, d.refit_stop
    X, y = d.train.iloc[:a], d.y_train[:a]
    T, labels = d.train.iloc[a:b].loc[d.tune_mask], d.y_train[a:b][d.tune_mask]
    pipe = build_candidate(
        "lightgbm", X, [], y, BASE, BASE["families"]["lightgbm"][1]
    ).fit(X, y)
    pd.testing.assert_frame_equal(pipe[0].transform(T), T)
    p = risk_scores(pipe, T)
    records = []
    for name in ["reference", "undersample"]:
        m = lgb(name, X, y)
        if name == "reference":
            np.testing.assert_array_equal(risk_scores(m, T), p)
        for count in [10, 40, 80, 160, 240]:
            prob = m.predict_proba(T, num_iteration=count)[:, 1]
            records.append(
                {
                    "variant": name,
                    "iterations": count,
                    "ap": float(average_precision_score(labels, prob)),
                    "saturated": float(np.mean((prob < 1e-12) | (prob > 1 - 1e-12))),
                }
            )
    save(
        ROOT / "audit/lgb-curve.json",
        {
            "feature_frame_equal": True,
            "pipeline_native_score_equal": True,
            "inner": records,
        },
    )


if __name__ == "__main__":
    run()
