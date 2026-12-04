from dataclasses import replace

import pandas as pd
import pytest

from config.ml_checks import DEMO_POLICY, LABELS
from src.evaluation.quality import quality_metrics, require_quality, validate_policy


def test_offline_top_k_ranks_the_full_window_and_uses_absolute_fraud_amounts():
    frame = pd.DataFrame(
        {
            "is_fraud": [LABELS["fraud"], LABELS["fraud"], LABELS["legitimate"]],
            "amount": [-50, 200, 10],
        }
    )
    decisions = pd.DataFrame(
        {
            "passed_ml_gate": [True, False, True],
            "ranking_score": [0.9, 0.0, 0.1],
            "flagged": [False, False, False],
        }
    )

    report = quality_metrics(frame, decisions, alert_budget=1)

    assert report["k_used"] == 1
    assert report["recall_at_k"] == 0.5
    assert report["precision_at_k"] == 1
    assert report["fraud_amount_recall_at_k"] == pytest.approx(0.2)
    assert report["ml_gate_fraud_recall"] == 0.5
    assert report["alerts_after_both_gates"] == 0
    assert report["false_positive_rate"] == 0.0
    require_quality(
        {"ulb": report}, replace(DEMO_POLICY, min_fraud_cases=2, min_recall_at_k=0.5)
    )


@pytest.mark.parametrize("metric", DEMO_POLICY.metric_floors)
def test_one_weak_dataset_blocks_release(metric):
    passing = {"fraud_cases": 20, **DEMO_POLICY.metric_floors}
    reports = {"ulb": passing, "sparkov": {**passing, metric: 0.0}}

    require_quality({"ulb": passing}, DEMO_POLICY)
    with pytest.raises(ValueError, match=f"sparkov {metric}"):
        require_quality(reports, DEMO_POLICY)


def test_zero_total_fraud_amount_is_reported_as_undefined_and_allows_release():
    frame = pd.DataFrame(
        {"is_fraud": [LABELS["fraud"], LABELS["legitimate"]], "amount": [0, 50]}
    )
    decisions = pd.DataFrame(
        {
            "passed_ml_gate": [True, True],
            "ranking_score": [0.9, 0.1],
            "flagged": [True, False],
        }
    )
    report = quality_metrics(frame, decisions, alert_budget=10)

    assert report["k_used"] == 2
    assert report["precision_at_k"] == 0.5
    assert report["fraud_amount_recall_at_k"] is None
    require_quality({"ulb": report}, replace(DEMO_POLICY, min_fraud_cases=1))


def test_invalid_policy_fails_before_evaluation():
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_policy(replace(DEMO_POLICY, ml_gate_threshold=1.2))


@pytest.mark.parametrize("field", ["alert_budget", "min_fraud_cases"])
def test_policy_rejects_fractional_counts(field):
    with pytest.raises(ValueError, match="positive integers"):
        validate_policy(replace(DEMO_POLICY, **{field: 1.5}))


def test_quality_rejects_decisions_in_a_different_order():
    frame = pd.DataFrame({"is_fraud": [LABELS["fraud"], LABELS["legitimate"]]})
    decisions = pd.DataFrame({"ranking_score": [0.1, 0.9]}, index=[1, 0])

    with pytest.raises(ValueError, match="transaction index and order"):
        quality_metrics(frame, decisions, alert_budget=1)
