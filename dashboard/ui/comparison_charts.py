# Vẽ biểu đồ so sánh chỉ số, đường Precision–Recall và kết quả theo fold.
import plotly.graph_objects as go
import streamlit as st

from dashboard.services.comparison import METRICS, MODEL_NAMES, Candidate, metric_value
from dashboard.ui.charts import PLOT_CONFIG, _layout
from dashboard.ui.components import empty_state, section

PALETTE = ("#0e766b", "#544aa0", "#b14c31", "#2861a3", "#99631b", "#8a4580", "#357642")


def _draw(fig: go.Figure, key: str, height: int = 330, legend: bool = False) -> None:
    _layout(fig, height)
    if legend:
        fig.update_layout(
            margin={"b": 89},
            legend={
                "yref": "paper",
                "yanchor": "top",
                "y": -0.28,
                "font": {"size": 11},
            },
        )
    st.plotly_chart(fig, theme=None, width="stretch", config=PLOT_CONFIG, key=key)


def _value_format(metric: str) -> str:
    return ".2%" if METRICS[metric][1] else ".4f" if metric == "AP" else ".2f"


def _axis_format(metric: str) -> str:
    return ".0%" if METRICS[metric][1] else "~g"


def comparison_bars(
    candidates: list[Candidate], metric: str, budget: float, labels: dict, colors: dict
) -> None:
    section("Metric comparison", metric)
    rows = [(row, metric_value(row.metrics, metric, budget)) for row in candidates]
    defined = [(row, value) for row, value in rows if value is not None]
    if not defined:
        empty_state(
            "Metric unavailable", "Choose another metric or review budget.", "bar_chart"
        )
        return
    if len(defined) < len(candidates):
        st.caption(
            f"{len(defined)} of {len(candidates)} selected versions report this metric."
        )

    versions = [row.version for row, _ in defined]
    fmt = _value_format(metric)
    suffix = "×" if metric == "AP lift" else ""
    fig = go.Figure(
        go.Bar(
            x=[value for _, value in defined],
            y=versions,
            orientation="h",
            marker_color=[colors[version] for version in versions],
            customdata=[[MODEL_NAMES[row.name], row.version] for row, _ in defined],
            hovertemplate=f"%{{customdata[0]}}<br>%{{customdata[1]}}<br>{metric} %{{x:{fmt}}}{suffix}<extra></extra>",
        )
    )
    fig.update_yaxes(
        tickmode="array",
        tickvals=versions,
        ticktext=[labels[version] for version in versions],
        autorange="reversed",
        showgrid=False,
    )
    fig.update_xaxes(
        tickformat=_axis_format(metric), ticksuffix=suffix, rangemode="tozero"
    )
    _draw(fig, "comparison_bars", height=max(330, 34 * len(defined) + 112))


def precision_recall(
    candidates: list[Candidate], prevalence: float, labels: dict, colors: dict
) -> None:
    section("Precision–Recall", f"Fraud prevalence {prevalence:.3%}")
    available = [row for row in candidates if row.curve is not None]
    if not available:
        empty_state(
            "Precision–Recall curves unavailable",
            "This Core report includes summary metrics. A report with curve points will show them here.",
            "query_stats",
        )
        return
    if len(available) < len(candidates):
        st.caption(
            f"{len(available)} of {len(candidates)} selected versions include a Core curve."
        )
    fig = go.Figure()
    for row in available:
        recall, precision = row.curve
        fig.add_scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=labels[row.version],
            meta=row.version,
            line={"color": colors[row.version], "width": 2.5, "shape": "hv"},
            hovertemplate="%{meta}<br>Recall %{x:.2%}<br>Precision %{y:.2%}<extra>%{fullData.name}</extra>",
        )
    fig.add_hline(y=prevalence, line_dash="dot", line_color="#667977", line_width=1)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    fig.update_xaxes(title="Recall", range=[0, 1.025], tickvals=ticks, tickformat=".0%")
    fig.update_yaxes(
        title="Precision", range=[0, 1.025], tickvals=ticks, tickformat=".0%"
    )
    _draw(fig, "comparison_pr", legend=True)


def fold_comparison(
    candidates: list[Candidate], metric: str, budget: float, labels: dict, colors: dict
) -> None:
    available = [row for row in candidates if row.folds]
    if not available:
        return
    # Giữ thứ tự thời gian của Core và chỉ nối các fold có cùng nhóm giao dịch.
    by_version = {
        row.version: {
            (
                fold.cohort_sha256,
                fold.metrics["rows"],
                fold.metrics["fraud_cases"],
            ): fold
            for fold in row.folds
        }
        for row in available
    }
    ordered = [
        key
        for key in by_version[available[0].version]
        if all(key in folds for folds in by_version.values())
    ]

    with st.container(border=True, key="panel_comparison_folds"):
        section("Performance by fold", metric)
        if not ordered:
            empty_state(
                "No shared fold cohorts",
                "Choose versions evaluated on the same folds.",
                "timeline",
            )
            return
        if len(available) < len(candidates):
            st.caption(
                f"{len(available)} of {len(candidates)} selected versions include fold results."
            )
        fig = go.Figure()
        fmt = _value_format(metric)
        suffix = "×" if metric == "AP lift" else ""
        for row in available:
            values = [
                metric_value(by_version[row.version][key].metrics, metric, budget)
                for key in ordered
            ]
            if any(value is not None for value in values):
                fig.add_scatter(
                    x=list(range(len(ordered))),
                    y=values,
                    name=labels[row.version],
                    meta=row.version,
                    mode="lines+markers",
                    line={"color": colors[row.version], "width": 2.5},
                    hovertemplate=f"%{{meta}}<br>{metric} %{{y:{fmt}}}{suffix}<extra>%{{fullData.name}}</extra>",
                )
        if not fig.data:
            empty_state(
                "Fold metric unavailable",
                "Choose another metric or review budget.",
                "timeline",
            )
            return
        first = by_version[available[0].version]
        fig.update_xaxes(
            title="Fold",
            tickmode="array",
            tickvals=list(range(len(ordered))),
            ticktext=[first[key].label for key in ordered],
        )
        fig.update_yaxes(
            title=metric, tickformat=_axis_format(metric), ticksuffix=suffix
        )
        _draw(fig, "comparison_folds", legend=True)
