import numpy as np
import pandas as pd
import pytest

from src.evaluation.plot_data import build_plot_data


def test_threshold_uses_strict_gate_cutoff_and_confusion_uses_actual_alerts():
    frame = pd.DataFrame({"is_fraud": [0, 1, 1, 0]})
    decisions = pd.DataFrame(
        {"ranking_score": [0.9, 0.9, 0.8, 0.0], "flagged": [True, True, False, False]}
    )

    data = build_plot_data(frame, decisions, network_threshold=0.8, k_used=1)

    sweep = data["by_threshold"]
    operating = sweep["thresholds"].index(0.8)
    no_alerts = sweep["thresholds"].index(0.9)
    assert sweep["precision"][operating] == 0.5
    assert sweep["recall"][operating] == 0.5
    assert sweep["precision"][no_alerts] is None
    assert sweep["recall"][no_alerts] == 0
    assert data["confusion"] == [[1, 1], [1, 1]]


def test_fixed_fpr_markers_respect_the_limit_even_when_scores_are_tied():
    scores = np.r_[[0.95, 0.85, 0.8, 0.7, 0.9, 0.8, 0.8], np.zeros(197)]
    frame = pd.DataFrame({"is_fraud": [1] * 4 + [0] * 200})
    decisions = pd.DataFrame({"ranking_score": scores, "flagged": scores > 0.5})

    data = build_plot_data(frame, decisions, network_threshold=0.5, k_used=2)

    assert data["roc"]["limits"] == [
        {"target": 0.005, "fpr": 0.005, "recall": 0.5},
        {"target": 0.01, "fpr": 0.005, "recall": 0.5},
    ]


@pytest.mark.parametrize(
    "amounts, expected", [([10, -50, 200, 0], 0.2), ([10, 0, 0, 0], None)]
)
def test_budget_preserves_tie_order_and_uses_absolute_amounts(amounts, expected):
    frame = pd.DataFrame({"is_fraud": [0, 1, 1, 0], "amount": amounts})
    decisions = pd.DataFrame(
        {"ranking_score": [0.9, 0.9, 0.8, 0.0], "flagged": [True, True, True, False]}
    )

    data = build_plot_data(frame, decisions, network_threshold=0.5, k_used=2)

    budget = data["budget"]
    assert budget["recall"][budget["alerts"].index(1)] == 0
    assert budget["recall"][budget["alerts"].index(2)] == 0.5
    if expected is None:
        assert budget["amount_recall"] is None
    else:
        assert budget["amount_recall"][budget["alerts"].index(2)] == pytest.approx(
            expected
        )
