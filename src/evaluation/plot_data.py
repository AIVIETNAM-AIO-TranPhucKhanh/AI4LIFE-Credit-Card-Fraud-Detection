import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from config.ml_checks import LABELS
from src.preprocessing.data_checks import LABEL_COLUMN

FPR_TARGETS = (0.005, 0.01)
BUDGET_RATES = (0.005, 0.01)
PLOT_POINTS = 601


def _sample_indices(size: int, *include: int) -> np.ndarray:
    """Thin a curve for export while keeping the endpoints and marked positions."""
    regular = np.linspace(0, size - 1, min(size, PLOT_POINTS), dtype=int)
    return np.union1d(regular, np.asarray(include, dtype=int))


def _roc_data(actual: np.ndarray, scores: np.ndarray) -> dict:
    """Record exact AUC and the best attainable recall at each FPR limit."""
    fpr, recall, _ = roc_curve(actual, scores, drop_intermediate=False)
    markers = np.searchsorted(fpr, FPR_TARGETS, side="right") - 1
    points = _sample_indices(len(fpr), *markers)
    return {
        "fpr": fpr[points].tolist(),
        "recall": recall[points].tolist(),
        "auc": float(auc(fpr, recall)),
        "limits": [
            {"target": target, "fpr": float(fpr[index]), "recall": float(recall[index])}
            for target, index in zip(FPR_TARGETS, markers, strict=True)
        ],
    }


def _precision_recall_data(
    actual: np.ndarray, scores: np.ndarray, network_threshold: float
) -> tuple[dict, dict]:
    """Prepare the PR curve and the effect of sweeping the second gate."""
    precision, recall, cutoffs = precision_recall_curve(actual, scores)
    points = _sample_indices(len(recall))
    pr = {"recall": recall[points].tolist(), "precision": precision[points].tolist()}

    # The first gate assigns a score of zero to rejected rows. The strict
    # comparison at nonnegative thresholds keeps those rows out of the alerts.
    thresholds = np.union1d(
        cutoffs[_sample_indices(len(cutoffs))], [0.0, network_threshold, 1.0]
    )
    indices = np.searchsorted(cutoffs, thresholds, side="right")
    by_threshold = {
        "thresholds": thresholds.tolist(),
        "precision": [
            float(precision[index]) if index < len(cutoffs) else None
            for index in indices
        ],
        "recall": recall[indices].tolist(),
        "network_threshold": network_threshold,
    }
    return pr, by_threshold


def _budget_data(
    frame: pd.DataFrame, actual: np.ndarray, scores: np.ndarray, k_used: int
) -> dict:
    """Accumulate caught fraud cases and absolute fraud amounts across top K."""
    size = len(actual)
    order = np.argsort(-scores, kind="stable")
    ranked_fraud = actual[order]
    marked_budgets = [max(1, int(size * rate)) for rate in BUDGET_RATES]
    budgets = _sample_indices(size + 1, k_used, *marked_budgets)
    caught = np.r_[0, np.cumsum(ranked_fraud)][budgets]
    recall = caught / actual.sum()

    amount_recall = None
    if "amount" in frame:
        fraud_amounts = frame["amount"].to_numpy(dtype=float)[order[ranked_fraud]]
        total = np.r_[0.0, np.cumsum(np.abs(fraud_amounts))]
        if np.isfinite(total[-1]) and total[-1] > 0:
            amount_recall = (total[caught] / total[-1]).tolist()

    return {
        "rows": size,
        "alerts": budgets.tolist(),
        "recall": recall.tolist(),
        "amount_recall": amount_recall,
        "marks": {
            f"{rate:.1%}": k
            for rate, k in zip(BUDGET_RATES, marked_budgets, strict=True)
        },
    }


def build_plot_data(
    frame: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    network_threshold: float,
    k_used: int,
) -> dict:
    """Turn one evaluated dataset and split into aggregate plot data."""
    actual = frame[LABEL_COLUMN].eq(LABELS["fraud"]).to_numpy()
    scores = decisions["ranking_score"].to_numpy()
    pr, by_threshold = _precision_recall_data(actual, scores, network_threshold)
    return {
        "roc": _roc_data(actual, scores),
        "precision_recall": pr,
        "by_threshold": by_threshold,
        "budget": _budget_data(frame, actual, scores, k_used),
        "confusion": confusion_matrix(
            actual, decisions["flagged"], labels=[False, True]
        ).tolist(),
    }
