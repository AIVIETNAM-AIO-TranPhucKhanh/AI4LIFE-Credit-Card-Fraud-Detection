"""Export Core comparison reports as headless Matplotlib figures."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.evaluation.comparison_report import BUDGETS
from src.evaluation.report_contract import _fixed_policy

INK = "#17293b"
MUTED = "#536777"
BUDGET_COLUMNS = (
    ("Recall@K", "recall", "#00796b"),
    ("Precision@K", "precision", "#285ea8"),
    ("Fraud Amount Recall@K", "fraud_amount_recall", "#a44817"),
)


def _figure(title, context, size=(8.0, 4.8)):
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=18, fontweight="bold", color=INK)
    axis = figure.subplots()
    axis.set_title(context, loc="left", fontsize=10, color=MUTED, pad=10)
    axis.tick_params(colors=INK)
    return figure, axis


def _save(figure, path):
    figure.savefig(path, dpi=160)
    figure.clear()


def _format(value, spec):
    return "N/A" if value is None else format(value, spec)


def _summary(models, context, path):
    figure, axis = _figure(
        "Model comparison", context, (10, max(3.2, 1.6 + 0.55 * len(models)))
    )
    axis.set_axis_off()
    rows = [
        [
            name,
            metrics["model_version"],
            _format(metrics["average_precision"], ".4f"),
            _format(metrics["ap_lift"], ".2f"),
        ]
        for name, metrics in models
    ]
    table = axis.table(
        cellText=rows,
        colLabels=["Model", "Version", "AP", "AP lift"],
        colWidths=(0.24, 0.48, 0.14, 0.14),
        bbox=(0.01, 0.06, 0.98, 0.89),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(INK)
            cell.get_text().set(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eef4f8" if row % 2 else "#e3edf3")
            cell.get_text().set_color(INK)
    _save(figure, path)


def _budget(models, rate, context, path):
    results = [metrics["budgets"][rate] for _, metrics in models]
    k = results[0]["k"]
    figure, axis = _figure(
        f"Top-K comparison · {float(rate):.1%} (K = {k:,})",
        context,
        (9.0, max(4.0, 2 + 0.55 * len(models))),
    )
    positions = np.arange(len(models))
    for offset, (label, key, color) in enumerate(BUDGET_COLUMNS, start=-1):
        values = [result[key] for result in results]
        y = positions + offset * 0.23
        axis.barh(
            y,
            [np.nan if value is None else value for value in values],
            height=0.21,
            label=label,
            color=color,
        )
        for position, value in zip(y, values, strict=True):
            axis.text(
                0.01 if value is None else value + 0.012,
                position,
                _format(value, ".1%"),
                va="center",
                color=MUTED,
                fontsize=8,
            )
    axis.set_yticks(positions, labels=[name for name, _ in models])
    axis.invert_yaxis()
    axis.set(xlim=(0, 1.10), xlabel="Metric value")
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e4ecf2")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    _save(figure, path)


def _policy(models, context, path):
    figure, axis = _figure(
        "Actual decisions at fixed thresholds",
        context,
        (12, max(3.2, 1.6 + 0.55 * len(models))),
    )
    axis.set_axis_off()
    rows = []
    for name, metrics in models:
        _fixed_policy(metrics)
        rows.append(
            [
                name,
                metrics["score_kind"],
                f">= {metrics['threshold']:.6g}",
                *(f"{metrics[key]:,}" for key in ("tp", "fp", "fn", "tn", "n_alerts")),
                f"{metrics['alert_rate']:.2%}",
            ]
        )
    table = axis.table(
        cellText=rows,
        colLabels=[
            "Model",
            "Score",
            "Policy",
            "TP",
            "FP",
            "FN",
            "TN",
            "Alerts",
            "Alert rate",
        ],
        colWidths=(0.16, 0.2, 0.14, 0.08, 0.08, 0.08, 0.08, 0.08, 0.10),
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    _save(figure, path)


def _precision_recall(curves, context, path):
    figure, axis = _figure("Precision–Recall by model", context)
    for name, data in curves:
        axis.step(data["recall"], data["precision"], label=name, where="post")
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.04))
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(color="#e4ecf2")
    axis.legend()
    _save(figure, path)


def _fold_labels(report, folds):
    context_keys = ("dataset", "evaluation_split", "feature_profile")
    labels = []
    for fold in folds:
        if (
            any(fold[key] != report[key] for key in context_keys)
            or fold["models"].keys() != report["models"].keys()
        ):
            raise ValueError(
                "fold reports must use the same dataset, split, feature profile, and models"
            )
        labels.append(str(fold.get("fold_id", fold["run_id"])))
    if len(labels) == 1 or len(set(labels)) != len(labels):
        raise ValueError("provide at least two fold reports with distinct fold IDs")
    return labels


def _fold_plot(models, folds, labels, context, path):
    figure, axis = _figure("Average precision across folds", context)
    for name, _ in models:
        ap = [fold["models"][name]["average_precision"] for fold in folds]
        axis.plot(labels, ap, marker="o", label=name)
    axis.set(xlabel="Fold", ylabel="Average precision", ylim=(0, 1.04))
    axis.tick_params(axis="x", labelrotation=15)
    axis.grid(axis="y", color="#e4ecf2")
    axis.legend()
    _save(figure, path)


def render_report(report: dict, output: Path, *, folds: tuple[dict, ...] = ()) -> int:
    """Write model comparison PNGs to a fresh directory."""
    if output.exists():
        raise ValueError(f"choose a fresh output directory: {output}")
    labels = _fold_labels(report, folds)
    models = sorted(
        report["models"].items(),
        key=lambda item: (
            item[1]["average_precision"] is None,
            -(item[1]["average_precision"] or 0),
            item[0],
        ),
    )
    data = models[0][1]
    cohort = f" / {data['cohort']}" if data.get("cohort") is not None else ""
    context = (
        f"{report['dataset']} / {report['evaluation_split']} / {report['feature_profile']}{cohort}"
        f"\n{report['run_id']} · {data['rows']:,} transactions · {data['fraud_cases']:,} frauds"
        f" ({data['fraud_prevalence']:.2%})"
    )
    curves = [
        (name, metrics["precision_recall_curve"])
        for name, metrics in models
        if metrics.get("precision_recall_curve") is not None
    ]

    policies = [(name, row) for name, row in models if "threshold_operator" in row]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "plots"
        staged.mkdir()
        _summary(models, context, staged / "metrics-summary.png")
        for rate in BUDGETS:
            _budget(models, rate, context, staged / f"top-k-{rate}.png")
        if curves:
            coverage = f"{len(curves)} of {len(models)} models provide curve points"
            _precision_recall(
                curves, f"{context}\n{coverage}", staged / "precision-recall.png"
            )
        if policies:
            coverage = f"{len(policies)} of {len(models)} models provide fixed-threshold counts"
            _policy(policies, f"{context}\n{coverage}", staged / "fixed-policy.png")
        if folds:
            cohort = f"{report['dataset']} / {report['evaluation_split']} / {report['feature_profile']}"
            _fold_plot(models, folds, labels, cohort, staged / "ap-by-fold.png")
        count = len(list(staged.iterdir()))
        staged.rename(output)
    return count
