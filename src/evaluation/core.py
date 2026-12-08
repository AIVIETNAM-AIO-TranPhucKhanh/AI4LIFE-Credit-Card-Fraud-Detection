"""Offline metrics and validation threshold policy for a single native profile."""

from decimal import Decimal
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

BUDGETS = (0.005, 0.01)
DEFAULT_REPORTS = Path("experiments/core-v0.1.1")


def _numbers(values, name):
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.dtype.kind not in "ifub":
        raise ValueError(f"{name} must be a one-dimensional numeric vector")
    out = arr.astype(float, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("budget must be a fraction in [0, 1]")
    return float(value)


def budget_count(size, fraction):
    """Whole alert slots, with the shared decimal floor convention."""
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
        raise ValueError("size must be a nonnegative integer")
    return int(Decimal(str(_fraction(fraction))) * int(size))


def select_threshold(scores, budget=0.005):
    """Largest attainable alert count within floor(n * budget), using score >= t."""
    values = _numbers(scores, "scores")
    if not len(values) or np.any((values < 0) | (values > 1)):
        raise ValueError("validation scores must be nonempty and in [0, 1]")
    k = budget_count(len(values), _fraction(budget))
    if k == len(values):
        return float(values.min())
    # The best rejected score is the first score below the allowed top K.
    # Exclude its entire tie group when a scalar threshold cannot split it.
    rejected = np.partition(values, len(values) - k - 1)[len(values) - k - 1]
    if k and (values > rejected).sum() == k:
        return float(values[values > rejected].min())
    return float(np.nextafter(rejected, np.inf))


def _validated(y, scores, amounts, ids):
    indexed = [x.index for x in (y, scores, amounts, ids) if isinstance(x, pd.Series)]
    if any(not index.equals(indexed[0]) for index in indexed[1:]):
        raise ValueError("metric series must have matching indices")
    labels = _numbers(y, "labels")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")
    values = _numbers(scores, "scores")
    money = np.abs(_numbers(amounts, "amounts"))
    keys = np.asarray(ids)
    if (
        keys.shape != labels.shape
        or money.shape != labels.shape
        or values.shape != labels.shape
    ):
        raise ValueError("labels, scores, amounts and transaction IDs must align")
    if pd.isna(keys).any():
        raise ValueError("missing transaction ID")
    keys = keys.astype(str)
    if np.any(np.char.strip(keys) == "") or len(np.unique(keys)) != len(keys):
        raise ValueError("transaction IDs must be nonempty and unique")
    return labels.astype(bool), values, money, keys


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _at_k(labels, money, order, k):
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    chosen = order[:k]
    hits = labels[chosen]
    return {
        "k": len(chosen),
        "tp": int(hits.sum()),
        "precision": _ratio(hits.sum(), len(chosen)),
        "recall": _ratio(hits.sum(), labels.sum()),
        "fraud_amount_recall": _ratio(money[chosen][hits].sum(), money[labels].sum()),
    }


def at_k(y, scores, amounts, ids, k):
    """Break score ties by ascending lexical transaction ID across all candidates."""
    labels, values, money, keys = _validated(y, scores, amounts, ids)
    return _at_k(labels, money, np.lexsort((keys, -values)), k)


def evaluate(y, scores, amounts, ids, threshold, *, include_curve=False):
    labels, values, money, keys = _validated(y, scores, amounts, ids)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
    ):
        raise ValueError("threshold must be finite")
    order = np.lexsort((keys, -values))
    flagged = values >= threshold
    tp = int((labels & flagged).sum())
    fp = int((~labels & flagged).sum())
    pos = int(labels.sum())
    n = len(labels)
    neg = n - pos
    fn = pos - tp
    ap = float(average_precision_score(labels, values)) if pos else None
    neg_scores = np.sort(values[~labels])[::-1]
    recalls = {}
    for fraction in BUDGETS:
        # Strict inequality excludes the full tie group at the first disallowed FP.
        recalls[str(fraction)] = (
            float(np.mean(values[labels] > neg_scores[budget_count(neg, fraction)]))
            if pos and neg
            else None
        )
    prevalence = _ratio(pos, n)
    result = {
        "rows": n,
        "fraud_cases": pos,
        "fraud_prevalence": prevalence,
        "average_precision": ap,
        "roc_auc": float(roc_auc_score(labels, values)) if pos and neg else None,
        "ap_lift": _ratio(ap, prevalence) if pos else None,
        "recall_at_fpr": recalls,
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": neg - fp,
        "n_alerts": tp + fp,
        "alert_rate": _ratio(tp + fp, n),
        "fpr": _ratio(fp, neg),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, pos),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "budgets": {
            str(f): _at_k(labels, money, order, budget_count(n, f)) for f in BUDGETS
        },
    }
    if include_curve and pos and neg:
        precision, recall, _ = precision_recall_curve(
            labels, values, drop_intermediate=True
        )
        result["precision_recall_curve"] = {
            "recall": recall.tolist(),
            "precision": precision.tolist(),
        }
    return result
