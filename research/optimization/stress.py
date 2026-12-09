"""Post-freeze diagnostics of development errors, attribution, missingness and delay."""

import json

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import average_precision_score

from research.optimization.common import OLD, PROFILES, ROOT, cohorts, save, source_path
from src.features.native import CATEGORICAL
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development


def run(profile):
    dataset, _, clock = PROFILES[profile]
    data = cohorts(profile)
    train, valid, *_ = load_development(dataset, source_path(dataset))
    models = json.loads(
        (OLD / profile / "comparison.json").read_text(encoding="utf-8")
    )["models"]
    reg = Registry(OLD / "registry")
    _, tree = reg.load(dataset, models["catboost"]["model_version"])
    _, linear = reg.load(dataset, models["logistic"]["model_version"])
    coef = linear.steps[-1][1].coef_[0]
    names = linear.steps[0][1].get_feature_names_out()
    idx = np.random.default_rng(42).choice(
        len(valid), min(4096, len(valid)), replace=False
    )
    shap = tree.get_feature_importance(
        Pool(data.valid.iloc[idx], cat_features=CATEGORICAL[dataset]),
        type="ShapValues",
        thread_count=4,
    )
    importance = np.abs(shap[:, :-1]).mean(axis=0)
    y = data.y_valid
    s = risk_scores(tree, data.valid)
    valclock = (
        pd.to_datetime(valid[clock]).to_numpy(dtype="datetime64[s]").astype(int)
        if dataset == "sparkov"
        else valid[clock].to_numpy()
    )
    delay = 3600 if dataset == "ulb" else 86400
    mature = valclock <= valclock[-1] - delay
    altered = data.valid.copy()
    if dataset == "sparkov":
        altered["category"] = "unknown_simulated"
    elif dataset == "ieee-cis":
        altered["C1"] = 0
        altered["C1_missing"] = 1
    else:
        altered["V14"] = data.train.iloc[: data.refit_stop]["V14"].median()
    changed = risk_scores(tree, altered)
    p = ROOT / "decisions" / profile / "catboost.json"
    threshold = json.loads(p.read_text(encoding="utf-8"))["ranking"]["threshold"]
    alert = s >= threshold
    mlp = risk_scores(reg.load(dataset, models["mlp"]["model_version"])[1], data.valid)
    other = json.loads((p.parent / "mlp.json").read_text(encoding="utf-8"))["ranking"][
        "threshold"
    ]
    amount = {"ulb": "Amount", "sparkov": "amt", "ieee-cis": "TransactionAmt"}[dataset]
    money = train[amount].to_numpy()[: data.refit_stop]
    q = np.unique(np.quantile(money, np.linspace(0, 1, 11)))
    q[0], q[-1] = -np.inf, np.inf
    p0 = np.histogram(money, q)[0] / len(money)
    p1 = np.histogram(data.amounts, q)[0] / len(y)
    diagnostics = {
        "catboost_mean_abs_shap": dict(
            zip(data.valid.columns, importance.tolist(), strict=True)
        ),
        "logistic_largest_abs_coefficients": {
            str(names[i]): float(coef[i]) for i in np.argsort(-np.abs(coef))[:12]
        },
        "shap_rows": len(idx),
        "error_quantiles": {},
        "shift": {
            "train_prevalence": float(data.y_train[: data.refit_stop].mean()),
            "outer_prevalence": float(y.mean()),
            "amount_train_decile_proportions": p0.tolist(),
            "amount_outer_proportions": p1.tolist(),
        },
        "hypothetical_delay_seconds": delay,
        "eligible_after_delay": int(mature.sum()),
        "ap_delay_subset": float(average_precision_score(y[mature], s[mature])),
        "original_ap": float(average_precision_score(y, s)),
        "stress_ap": float(average_precision_score(y, changed)),
        "stress_alert_changes": int(((changed >= threshold) != alert).sum()),
        "mlp_alert_disagreements": int(((mlp >= other) != alert).sum()),
        "missing_input_rejected": False,
    }
    from src.features.native import RAW_FIELDS, FeatureSession

    try:
        FeatureSession(dataset).transform(
            valid[RAW_FIELDS[dataset]].iloc[:1].drop(columns=[amount])
        )
    except ValueError:
        diagnostics["missing_input_rejected"] = True
    for label, mask in {"fp": alert & (y == 0), "fn": ~alert & (y == 1)}.items():
        diagnostics["error_quantiles"][label] = {
            "n": int(mask.sum()),
            "score": np.quantile(s[mask], [0, 0.5, 1]).tolist() if mask.any() else [],
            "amount": np.quantile(data.amounts[mask], [0.5, 0.95]).tolist()
            if mask.any()
            else [],
        }
    save(ROOT / "stress" / (profile + ".json"), diagnostics)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
