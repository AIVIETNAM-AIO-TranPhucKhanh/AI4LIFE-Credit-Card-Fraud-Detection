"""Score and decision summaries. Ties are indivisible for threshold policies."""

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

RATES = (0.001, 0.01, 0.05)


def cutoff(genuine_scores, rate):
    """Most permissive observed negative-score boundary with <= floor(rate*n) FP.
    The next representable float above the first excluded negative score keeps a whole tie out.
    """
    values = np.asarray(genuine_scores, dtype=float)
    if not len(values) or not np.isfinite(values).all() or not 0 <= rate < 1:
        raise ValueError("invalid negative scores or FPR limit")
    k = int(np.floor(rate * len(values)))
    boundary = np.partition(values, len(values) - k - 1)[len(values) - k - 1]
    return float(np.nextafter(boundary, np.inf))


def decisions(y, score, amount, t):
    y = np.asarray(y) == 1
    flag = np.asarray(score) >= t
    captured = flag & y
    tp = int(captured.sum())
    fp = int((flag & ~y).sum())
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fn - fp
    return {
        "threshold": float(t),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "alerts": tp + fp,
        "alert_rate": (tp + fp) / len(y),
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fp / (fp + tn),
        "fraud_amount_recall": float(amount[captured].sum() / amount[y].sum())
        if amount[y].sum() > 0
        else None,
    }


def report(y, score, amt, ids, thresholds):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    amt = np.asarray(amt, dtype=float)
    if (
        set(np.unique(y)) != {0, 1}
        or len(np.unique(ids)) != len(y)
        or not (
            np.isfinite(score).all()
            and np.isfinite(amt).all()
            and ((0 <= score) & (score <= 1)).all()
            and (amt >= 0).all()
        )
    ):
        raise ValueError("invalid matched observation")
    precision, recall, _ = precision_recall_curve(y, score)
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    order = np.lexsort((np.asarray(ids, dtype=str), -score))
    top = {}
    for rate in (0.005, 0.01):
        k = int(np.floor(rate * len(y)))
        ix = order[:k]
        top[str(rate)] = {
            "k": k,
            "recall": float(y[ix].sum() / y.sum()),
            "precision": float(y[ix].mean()) if k else None,
        }
    return {
        "rows": len(y),
        "fraud": int(y.sum()),
        "ap": float(average_precision_score(y, score)),
        "pr_auc_trapezoidal": float(auc(recall, precision)),
        "roc_auc": float(roc_auc_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "log_loss": float(log_loss(y, score, labels=[0, 1])),
        "oracle_eval_recall_at_fpr": {
            str(r): float(tpr[fpr <= r].max()) for r in RATES
        },
        "oracle_eval_fpr_at_recall": {
            str(r): float(fpr[tpr >= r].min()) for r in (0.5, 0.8, 0.9)
        },
        "topk": top,
        "policies": {key: decisions(y, score, amt, t) for key, t in thresholds.items()},
    }
