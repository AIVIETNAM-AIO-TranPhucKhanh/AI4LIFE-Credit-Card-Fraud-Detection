import math

import pandas as pd
from sklearn.metrics import average_precision_score

from config.ml_checks import LABELS, QualityPolicy
from src.preprocessing.data_checks import LABEL_COLUMN


def validate_policy(policy: QualityPolicy) -> None:
    probabilities = (
        policy.ml_gate_threshold,
        policy.network_threshold,
        *policy.metric_floors.values(),
    )
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
        raise ValueError("score thresholds and quality floors must be between 0 and 1")
    counts = (policy.alert_budget, policy.min_fraud_cases)
    if any(type(value) is not int or value < 1 for value in counts):
        raise ValueError(
            "alert budget and minimum fraud count must be positive integers"
        )


def quality_metrics(
    frame: pd.DataFrame, decisions: pd.DataFrame, alert_budget: int
) -> dict[str, float | int | None]:
    """Evaluate both gates together on one dataset window."""
    if not frame.index.equals(decisions.index):
        raise ValueError("decisions must match the transaction index and order")
    actual_fraud = frame[LABEL_COLUMN].eq(LABELS["fraud"])
    positives = int(actual_fraud.sum())
    negatives = len(frame) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("quality metrics require both fraud and legitimate rows")
    if type(alert_budget) is not int or alert_budget < 1:
        raise ValueError("alert budget must be a positive integer")

    evaluated = decisions.assign(
        is_fraud=actual_fraud, abs_amount=frame["amount"].astype(float).abs()
    )
    alerts = evaluated.loc[evaluated["flagged"]]
    # Đánh giá offline xếp hạng cả tập, giữ nguyên thứ tự gốc khi đồng điểm.
    top_ranked = evaluated.sort_values(
        "ranking_score", ascending=False, kind="stable"
    ).head(alert_budget)
    caught_fraud = top_ranked.loc[top_ranked["is_fraud"]]
    fraud_amount = float(evaluated.loc[actual_fraud, "abs_amount"].sum())
    return {
        "rows": len(frame),
        "fraud_cases": positives,
        "fraud_prevalence": positives / len(frame),
        "fraction_sent_to_network": float(decisions["passed_ml_gate"].mean()),
        "ml_gate_fraud_recall": int((decisions["passed_ml_gate"] & actual_fraud).sum())
        / positives,
        "average_precision": float(
            average_precision_score(actual_fraud, decisions["ranking_score"])
        ),
        "k_used": len(top_ranked),
        "recall_at_k": len(caught_fraud) / positives,
        "precision_at_k": len(caught_fraud) / len(top_ranked),
        "fraud_amount_recall_at_k": (
            float(caught_fraud["abs_amount"].sum()) / fraud_amount
            if fraud_amount > 0
            else None
        ),
        "alerts_after_both_gates": len(alerts),
        "false_positive_rate": int((~alerts["is_fraud"]).sum()) / negatives,
    }


def require_quality(holdout_reports: dict, policy: QualityPolicy) -> None:
    """Check release floors and sample size. Fraud amount recall is report-only."""
    if not holdout_reports:
        raise ValueError("no holdout reports")

    floors = {
        "fraud_cases": policy.min_fraud_cases,
        **policy.metric_floors,
    }
    failures = []
    for dataset, metrics in holdout_reports.items():
        for name, floor in floors.items():
            value = metrics.get(name)
            if value is None:
                failures.append(f"{dataset} {name} is undefined, minimum={floor}")
            elif not value >= floor:
                failures.append(f"{dataset} {name}={value:.4g}, minimum={floor}")
    if failures:
        raise ValueError("release blocked:\n" + "\n".join(failures))
