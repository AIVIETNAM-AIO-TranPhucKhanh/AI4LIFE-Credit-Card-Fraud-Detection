"""Fresh paired fits and independent metric checks for a weak and a strong trial."""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from research.optimization.common import PROFILES, ROOT, cohorts, save, source_path
from research.optimization.diagnostics import lgb
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development


def run():
    d = cohorts("ulb")
    a, b = d.fit_stop, d.refit_stop
    T = d.train.iloc[a:b].loc[d.tune_mask]
    y = d.y_train[a:b][d.tune_mask]
    raw, *_ = load_development("ulb", source_path("ulb"))
    clock = raw[PROFILES["ulb"][2]].iloc[a:b].loc[d.tune_mask].to_numpy()
    mid = len(clock) // 2
    results = {
        "imbalance_policy_clocks": [float(clock[mid - 1]), float(clock[mid])],
        "trials": [],
    }
    for option in ["reference", "undersample"]:
        expected = json.loads(
            (ROOT / "diagnostics" / "ulb" / f"{a}-lightgbm-{option}.json").read_text(
                encoding="utf-8"
            )
        )
        est = lgb(option, d.train.iloc[:a], d.y_train[:a])
        score = risk_scores(est, T)
        obs = {
            "AP": float(average_precision_score(y, score)),
            "auc": float(roc_auc_score(y, score)),
            "saturated": float(np.mean((score < 1e-12) | (score > 1 - 1e-12))),
        }
        for key, value in obs.items():
            np.testing.assert_allclose(value, expected[key], rtol=0, atol=1e-12)
        results["trials"].append({"variant": option, "checked": obs})
    save(ROOT / "audit" / "repro.json", results)


if __name__ == "__main__":
    run()
