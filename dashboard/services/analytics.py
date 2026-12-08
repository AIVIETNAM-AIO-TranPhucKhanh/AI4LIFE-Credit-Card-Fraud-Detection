# Áp dụng ngưỡng cảnh báo, đánh giá các giao dịch có nhãn và tạo dữ liệu xuất.
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from dashboard.services.data_service import Dataset, transaction_ids
from dashboard.services.model_service import Model

CRITICAL_SCORE = 0.85


def labeled_scores(dataset: Dataset, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not dataset.allows_evaluation or dataset.fields.label is None:
        return np.array([], dtype=int), np.array([], dtype=float)
    labels = dataset.frame[dataset.fields.label].to_numpy(dtype=float, na_value=np.nan)
    known = np.isfinite(labels)
    return labels[known].astype(int), scores[known]


def ratio(a: int, b: int) -> float | None:
    return float(a / b) if b else None


@dataclass
class Metrics:
    total: int
    flagged: int
    amount: float
    labeled: int
    tn: int
    fp: int
    fn: int
    tp: int
    ap: float | None

    @property
    def precision(self):
        return ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self):
        return ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self):
        return ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)


def evaluate(dataset: Dataset, scores: np.ndarray, threshold: float) -> Metrics:
    flagged = scores >= threshold
    with np.errstate(over="ignore", invalid="ignore"):
        flagged_amount = dataset.frame.loc[flagged, dataset.fields.amount].to_numpy(dtype=float).sum()
    if not np.isfinite(flagged_amount):
        raise ValueError(
            "The flagged amount exceeds the numeric range. Check the source amounts and units."
        )
    labels, known_scores = labeled_scores(dataset, scores)
    positive = labels == 1
    predicted = known_scores >= threshold
    return Metrics(
        len(scores),
        int(flagged.sum()),
        float(flagged_amount),
        len(labels),
        int((~positive & ~predicted).sum()),
        int((~positive & predicted).sum()),
        int((positive & ~predicted).sum()),
        int((positive & predicted).sum()),
        float(average_precision_score(labels, known_scores)) if len(np.unique(labels)) == 2 else None,
    )


def threshold_curve(labels: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    # Tìm trên các điểm đã sắp xếp để tính cả điểm bằng ngưỡng mà không cần chạy lại mô hình.
    thresholds = np.linspace(0, 1, 101)
    pos = np.sort(scores[labels == 1])
    neg = np.sort(scores[labels == 0])
    tp = len(pos) - np.searchsorted(pos, thresholds, side="left")
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame(
            {
                "Threshold": thresholds,
                "Precision": tp / (tp + fp),
                "Recall": tp / len(pos),
                "F1": 2 * tp / (len(pos) + tp + fp),
            }
        )


def alert_queue(dataset: Dataset, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    index = dataset.frame.index[scores >= threshold]
    rows = dataset.frame.loc[index]
    result = pd.DataFrame({"Transaction": transaction_ids(dataset, index)})
    if dataset.fields.time:
        result["Time"] = rows[dataset.fields.time]
    if "merchant" in rows:
        result["Merchant"] = rows["merchant"]
    result["Amount"] = rows[dataset.fields.amount]
    result["Risk score"] = scores[index]
    result["Priority"] = np.where(scores[index] >= CRITICAL_SCORE, "Critical", "Elevated")
    return result.sort_values("Risk score", ascending=False, kind="stable")


def report(dataset: Dataset, model: Model, threshold: float, metrics: Metrics) -> dict:
    return {
        "dataset": dataset.name,
        "data_split": dataset.split,
        "model": model.name,
        "demo_model": model.demo,
        "decision_threshold": threshold,
        "amount_units": "source units",
        "total_transactions": metrics.total,
        "flagged_transactions": metrics.flagged,
        "flagged_amount": metrics.amount,
        "flagged_rate": metrics.flagged / metrics.total,
        "labeled_transactions": metrics.labeled,
        "confusion_matrix": {"tn": metrics.tn, "fp": metrics.fp, "fn": metrics.fn, "tp": metrics.tp}
        if metrics.labeled
        else None,
        "average_precision": metrics.ap,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


def scored_csv(dataset: Dataset, scores: np.ndarray, threshold: float, model: Model) -> bytes:
    columns = pd.DataFrame(
        {
            "scan_id": transaction_ids(dataset),
            "scan_score": scores,
            "scan_flagged": scores >= threshold,
            "scan_threshold": threshold,
            "scan_model": model.name,
        }
    )
    source = dataset.frame.copy(deep=False)
    # Giữ các cột kết quả cũ khi người dùng quét lại một CSV đã xuất.
    if set(source.columns).intersection(columns.columns):
        source = source.rename(
            columns={
                name: "source_" + name
                for name in source.columns
                if name in columns or name.startswith("source_")
            }
        )
    return pd.concat([source, columns], axis=1).to_csv(index=False).encode("utf-8-sig")
