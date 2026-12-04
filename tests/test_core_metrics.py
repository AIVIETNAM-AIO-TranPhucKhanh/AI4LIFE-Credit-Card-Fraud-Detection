import numpy as np
import pandas as pd
import pytest

from src.evaluation.core import at_k, evaluate, select_threshold


def test_known_ranking_and_operating_point():
    # b and c tie. b precedes c in the fixed lexical ordering.
    y = [1, 0, 1, 0]
    s = [0.8, 0.4, 0.4, 0.2]
    amounts = [-8, 100, 2, 100]
    ids = ["a", "b", "c", "d"]
    assert at_k(y, s, amounts, ids, 2) == {
        "k": 2,
        "tp": 1,
        "recall": 0.5,
        "precision": 0.5,
        "fraud_amount_recall": 0.8,
    }
    assert at_k(y[::-1], s[::-1], amounts[::-1], ids[::-1], 2) == at_k(
        y, s, amounts, ids, 2
    )
    assert at_k(y, s, amounts, ids, 20)["k"] == 4
    assert at_k(y, s, amounts, ids, 0)["precision"] is None
    report = evaluate(y, s, amounts, ids, 0.4)
    assert (report["tp"], report["fp"], report["tn"], report["fn"]) == (2, 1, 1, 0)
    assert report["f1"] == pytest.approx(0.8)
    assert report["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert report["recall_at_fpr"]["0.005"] == 0.5
    assert report["n_alerts"] == 3


@pytest.mark.parametrize("k", [-1, 2.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        at_k([1], [0.2], [10], ["a"], k)


def test_empty_one_class_zero_amount():
    empty = evaluate([], [], [], [], 0.4)
    assert empty["rows"] == 0 and empty["alert_rate"] is None
    no_fraud = evaluate([0], [0.4], [0], ["a"], 0.4)
    assert no_fraud["average_precision"] is None and no_fraud["roc_auc"] is None
    pos_only = evaluate([1], [0.4], [0], ["a"], 0.4)
    assert pos_only["average_precision"] == 1 and pos_only["fpr"] is None
    assert pos_only["budgets"]["0.01"]["fraud_amount_recall"] is None


@pytest.mark.parametrize(
    "args",
    [
        ([0, 1.1], [1, 1], [1, 2], ["a", "b"]),
        ([1], [np.inf], [3], ["a"]),
        ([1], [0.1], [np.nan], ["a"]),
        ([1], [0.1], [-23, 2], ["a"]),
        ([[0]], [[1]], [[1]], [["a"]]),
        ([0, 1], [0, 1], [0, 1], ["a", "a"]),
        ([0], [0], [0], [None]),
        (pd.Series([0], index=[7]), pd.Series([0], index=[8]), [1], ["a"]),
    ],
)
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        evaluate(*args, threshold=0.2)


def test_real_time_ties_and_budgets():
    for s in ([1, 1, 1, 1], [0.8, 0.4, 0.4, 0.2], [0.8, 0.6, 0.5, 0.3]):
        values = np.array(s)
        for k in range(5):
            t = select_threshold(values, k / 4)
            n = (values >= t).sum()
            possible = [(values >= x).sum() for x in values]
            assert n == max(x for x in [0, *possible] if x <= k)
    for invalid in ([], [float("nan")], [1.2]):
        with pytest.raises(ValueError):
            select_threshold(invalid)
    with pytest.raises(ValueError):
        select_threshold([1], -0.01)


def test_same_budget_for_all_rankings():
    y = [1, 0] * 100
    for scores in (np.arange(200) / 200, np.zeros(200)):
        rep = evaluate(y, scores, np.ones(200), list(map(str, range(200))), 0.5)
        assert [x["k"] for x in rep["budgets"].values()] == [1, 2]


def test_decimal_operating_budget_does_not_lose_a_slot():
    scores = np.arange(100) / 100
    for budget, expected in ((0.29, 29), (0.58, 58)):
        assert (scores >= select_threshold(scores, budget)).sum() == expected
