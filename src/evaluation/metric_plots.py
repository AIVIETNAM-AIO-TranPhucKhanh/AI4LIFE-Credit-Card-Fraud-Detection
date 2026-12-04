import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK = "#17293b"
TEAL = "#00796b"
BLUE = "#285ea8"
ORANGE = "#a44817"
MUTED = "#536777"

SUMMARY_ROWS = (
    ("Transactions", "rows", ",d"),
    ("Fraud cases", "fraud_cases", ",d"),
    ("Fraud prevalence", "fraud_prevalence", ".2%"),
    ("Average precision (AP)", "average_precision", ".4f"),
    ("ROC-AUC", "roc_auc", ".4f"),
    ("Recall@K", "recall_at_k", ".2%"),
    ("Precision@K", "precision_at_k", ".2%"),
    ("Fraud amount recall@K", "fraud_amount_recall_at_k", ".2%"),
    ("Alert budget used (K)", "k_used", ",d"),
    ("False positive rate", "false_positive_rate", ".2%"),
    ("Alerts after both gates", "alerts_after_both_gates", ",d"),
)


def _figure(title: str, context: str, size: tuple[float, float] = (7.6, 4.8)):
    """Create a standalone, headless figure with a shared title and style."""
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=19, fontweight="bold", color=INK, x=0.06, ha="left")
    axis = figure.subplots()
    axis.set_title(context, loc="left", fontsize=10, color=MUTED, pad=10)
    axis.tick_params(colors=INK)
    return figure, axis


def _rate_axis(axis, x_label: str, y_label: str, *, percent_x: bool = True) -> None:
    """Format performance charts with a common scale and percentage ticks."""
    axis.set(xlabel=x_label, ylabel=y_label, xlim=(-0.015, 1.015), ylim=(-0.025, 1.04))
    if percent_x:
        axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#b5c4d0")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e4ecf2")


def _save(figure: Figure, path: Path) -> None:
    """Write a PNG and release the figure's artists."""
    figure.savefig(path, dpi=160)
    figure.clear()


def _summary_table(metrics: dict, context: str, path: Path) -> None:
    """Render the metrics as a formatted table with explicit missing values."""
    figure, axis = _figure("Fraud detection metrics", context, (7.6, 5.4))
    axis.set_axis_off()
    rows = []
    for label, key, spec in SUMMARY_ROWS:
        value = metrics.get(key)
        rows.append((label, format(value, spec) if value is not None else "N/A"))

    table = axis.table(
        cellText=rows,
        colLabels=("Metric", "Value"),
        colWidths=(0.72, 0.28),
        bbox=(0.05, 0.025, 0.90, 0.94),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.PAD = 0.055 if column == 0 else 0.14
        cell.get_text().set_ha("left" if column == 0 else "right")
        if row == 0:
            cell.set_facecolor(INK)
            cell.get_text().set(color="white", fontweight="bold")
        elif SUMMARY_ROWS[row - 1][1] in {"average_precision", "recall_at_k"}:
            cell.set_facecolor("#d9f0ea")
            cell.get_text().set(color=TEAL, fontweight="bold")
        else:
            cell.set_facecolor("#f0f5f8" if row % 2 else "#e8eff5")
            cell.get_text().set_color(INK)
    _save(figure, path)


def _roc_plot(roc: dict, context: str, path: Path) -> None:
    """Plot ROC-AUC and mark attainable operating points at low FPR."""
    figure, axis = _figure("ROC curve", context)
    _rate_axis(axis, "False positive rate", "Recall (true positive rate)")
    axis.plot(
        roc["fpr"],
        roc["recall"],
        color=TEAL,
        linewidth=2.5,
        label=f"AUC {roc['auc']:.4f}",
    )
    axis.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1, label="Random ranking")
    for point in roc["limits"]:
        label = f"FPR ≤ {point['target']:.1%}  ·  Recall {point['recall']:.1%}"
        axis.scatter(point["fpr"], point["recall"], color=ORANGE, zorder=3, label=label)
    axis.legend(loc="lower right")
    _save(figure, path)


def _precision_recall_plot(pr: dict, metrics: dict, context: str, path: Path) -> None:
    """Plot ranking precision versus recall with AP and the prevalence baseline."""
    figure, axis = _figure("Precision–Recall curve", context)
    _rate_axis(axis, "Recall", "Precision")
    axis.plot(
        pr["recall"],
        pr["precision"],
        color=TEAL,
        linewidth=2.5,
        label=f"AP {metrics['average_precision']:.4f}",
    )
    prevalence = metrics["fraud_prevalence"]
    axis.axhline(
        prevalence,
        linestyle="--",
        color=MUTED,
        label=f"Fraud prevalence {prevalence:.2%}",
    )
    axis.legend(loc="lower left")
    _save(figure, path)


def _threshold_plot(data: dict, context: str, path: Path) -> None:
    """Show precision and recall as the second-gate threshold changes."""
    figure, axis = _figure("Precision and recall by threshold", context)
    _rate_axis(
        axis, "Second-gate threshold (first gate fixed)", "Rate", percent_x=False
    )
    axis.step(
        data["thresholds"],
        data["precision"],
        where="post",
        color=TEAL,
        linewidth=2.5,
        label="Precision",
    )
    axis.step(
        data["thresholds"],
        data["recall"],
        where="post",
        color=BLUE,
        linestyle="--",
        label="Recall",
    )
    threshold = data["network_threshold"]
    axis.axvline(
        threshold,
        linestyle="--",
        color=ORANGE,
        label=f"Operating threshold {threshold:.3g}",
    )
    axis.legend(loc="lower left")
    _save(figure, path)


def _budget_plot(
    data: dict, budget: int, context: str, path: Path, *, amount: bool = False
) -> None:
    """Plot the share of fraud cases or fraud amount captured at each budget."""
    title = "Fraud amount recall" if amount else "Fraud recall"
    figure, axis = _figure(f"{title} by alert budget", context)
    _rate_axis(axis, "Share of transactions flagged (top K)", title)
    alerts = np.asarray(data["alerts"])
    recall = np.asarray(data["amount_recall" if amount else "recall"])
    axis.step(alerts / data["rows"], recall, where="post", color=TEAL, linewidth=2.5)
    for label, k in {**data["marks"], "Budget used": budget}.items():
        index = np.searchsorted(alerts, k)
        marker, color = ("D", ORANGE) if label == "Budget used" else ("o", BLUE)
        axis.scatter(
            k / data["rows"],
            recall[index],
            marker=marker,
            color=color,
            zorder=3,
            label=f"{label}  ·  K={k:,}  ·  {recall[index]:.1%} recall",
        )
    axis.legend(loc="lower right")
    _save(figure, path)


def _confusion_plot(matrix: list, context: str, path: Path) -> None:
    """Show alert outcomes as counts, with colour scaled within each actual class."""
    figure, axis = _figure("Confusion matrix at operating thresholds", context)
    counts = np.asarray(matrix)
    share = counts / counts.sum(axis=1, keepdims=True)
    axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks([0, 1], ["Legitimate", "Fraud"])
    axis.set_yticks([0, 1], ["Legitimate", "Fraud"])
    axis.set(xlabel="Predicted label", ylabel="Actual label")
    outcomes = (("TN", "FP"), ("FN", "TP"))
    for row, column in np.ndindex(counts.shape):
        axis.text(
            column,
            row,
            f"{outcomes[row][column]}  ·  {counts[row, column]:,}\n"
            f"{share[row, column]:.1%} of actual class",
            ha="center",
            va="center",
            color="white" if share[row, column] >= 0.65 else INK,
            fontsize=11,
        )
    _save(figure, path)


def render_report(report: dict, plot_data: dict | None, output: Path) -> int:
    """Export a separate PNG per chart, dataset and split into a fresh directory."""
    if output.exists():
        raise ValueError(f"choose a fresh output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "plots"
        for split in ("validation", "holdout"):
            for dataset, metrics in report.get(split, {}).items():
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", dataset):
                    raise ValueError(f"invalid dataset name: {dataset!r}")
                target = staged / dataset / split
                target.mkdir(parents=True)
                context = f"{dataset.upper()}  /  {split}  /  {report['profile']}  /  {report['code_version'][:12]}"
                data = None if plot_data is None else plot_data[split][dataset]
                if data is not None:
                    metrics = {**metrics, "roc_auc": data["roc"]["auc"]}
                _summary_table(metrics, context, target / "metrics-summary.png")
                count += 1
                if data is None:
                    continue

                _roc_plot(data["roc"], context, target / "roc-curve.png")
                _precision_recall_plot(
                    data["precision_recall"],
                    metrics,
                    context,
                    target / "precision-recall-curve.png",
                )
                _threshold_plot(
                    data["by_threshold"],
                    context,
                    target / "precision-recall-by-threshold.png",
                )
                _budget_plot(
                    data["budget"],
                    metrics["k_used"],
                    context,
                    target / "recall-by-alert-budget.png",
                )
                _confusion_plot(
                    data["confusion"], context, target / "confusion-matrix.png"
                )
                count += 5
                if data["budget"]["amount_recall"] is not None:
                    _budget_plot(
                        data["budget"],
                        metrics["k_used"],
                        context,
                        target / "fraud-amount-recall-by-budget.png",
                        amount=True,
                    )
                    count += 1
        if count == 0:
            raise ValueError("report has no validation or holdout metrics")
        staged.rename(output)
    return count
