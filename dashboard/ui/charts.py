# Vẽ biểu đồ tương tác về điểm rủi ro, giao dịch theo thời gian và ngưỡng quyết định.
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from dashboard.services.analytics import threshold_curve
from dashboard.services.data_service import Dataset
from dashboard.ui.components import empty_state
from src.preprocessing.dataset_manifest import EVENT_TIME
from src.preprocessing.sparkov import TIMESTAMP_COLUMN

TEAL = "#318878"
CORAL = "#c96b46"
BLUE = "#5779a4"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def _layout(fig: go.Figure, height: int) -> None:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 6, "r": 14, "t": 26, "b": 66},
        font={"family": "Inter, Segoe UI, sans-serif", "size": 12, "color": "#41595e"},
        legend={
            "orientation": "h",
            "yref": "container",
            "y": 0,
            "yanchor": "bottom",
            "x": 0,
            "traceorder": "normal",
            "font": {"size": 12},
        },
        hoverlabel={"font_size": 13},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, fixedrange=True, automargin=True, title_standoff=5)
    fig.update_yaxes(gridcolor="#e3ebe8", zeroline=False, fixedrange=True, automargin=True, nticks=5)


def _threshold(fig: go.Figure, value: float) -> None:
    fig.add_vline(x=value, line_width=1.4, line_dash="dot", line_color="#584d46")
    fig.add_annotation(
        x=value,
        xref="x",
        y=1.03,
        yref="paper",
        text=f"Threshold {value:.2f}",
        showarrow=False,
        xanchor="right" if value > 0.78 else "left",
        yanchor="bottom",
        font={"color": "#695547", "size": 11},
    )


def risk_histogram(scores: np.ndarray, threshold: float) -> None:
    edges = np.linspace(0, 1, 21)
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    for values, color, name in (
        (scores[scores < threshold], TEAL, "Below threshold"),
        (scores[scores >= threshold], CORAL, "Flagged"),
    ):
        counts, _ = np.histogram(values, bins=edges)
        fig.add_bar(
            x=centers,
            y=counts,
            name=name,
            marker_color=color,
            width=0.041,
            customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate="%{customdata[0]:.2f}–%{customdata[1]:.2f}<br>%{y:,} transactions<extra>%{fullData.name}</extra>",
        )
    _layout(fig, 226)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".2f", title="Risk score")
    fig.update_yaxes(type="log", title="Transactions (log)", dtick=1)
    _threshold(fig, threshold)
    st.plotly_chart(fig, theme=None, width="stretch", config=PLOT_CONFIG, key="risk_histogram")


def transaction_activity(dataset: Dataset, scores: np.ndarray, threshold: float) -> None:
    # Dùng cùng bộ lọc thời điểm hợp lệ cho trục thời gian và mảng điểm rủi ro.
    raw = dataset.frame[dataset.fields.time]
    is_date = dataset.fields.time in (TIMESTAMP_COLUMN, EVENT_TIME) or pd.api.types.is_datetime64_any_dtype(raw)
    if is_date:
        times = pd.to_datetime(raw, errors="coerce")
        valid = times.notna().to_numpy()
        values = times[valid].to_numpy(dtype="datetime64[s]").astype("int64")
    else:
        times = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(times)
        values = times[valid] / 3600
    if len(values) < 2 or np.min(values) == np.max(values):
        empty_state(
            "Time range unavailable",
            "The activity view needs at least two distinct transaction times.",
            "schedule",
        )
        return
    edges = np.linspace(values.min(), values.max(), min(24, len(values)) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    x = pd.to_datetime(centers, unit="s") if is_date else centers
    flagged = scores[valid] >= threshold
    fig = go.Figure()
    for subset, name, color in ((~flagged, "Below threshold", TEAL), (flagged, "Flagged", CORAL)):
        counts, _ = np.histogram(values[subset], bins=edges)
        fig.add_bar(
            x=x,
            y=counts,
            name=name,
            marker_color=color,
            hovertemplate="%{y:,} transactions<extra>%{fullData.name}</extra>",
        )
    _layout(fig, 226)
    fig.update_layout(barmode="stack", bargap=0.15, hovermode="x unified")
    fig.update_xaxes(title="Transaction date (UTC)" if is_date else "Dataset time (hours)", nticks=5)
    fig.update_yaxes(title="Transactions", rangemode="tozero")
    st.plotly_chart(fig, theme=None, width="stretch", config=PLOT_CONFIG, key="transaction_activity")


def threshold_plot(labels: np.ndarray, scores: np.ndarray, threshold: float, view: str) -> None:
    fig = go.Figure()
    if view == "Threshold sweep":
        sweep = threshold_curve(labels, scores)
        for name, color in (("Precision", TEAL), ("Recall", BLUE), ("F1", CORAL)):
            fig.add_scatter(
                x=sweep["Threshold"],
                y=sweep[name],
                mode="lines",
                name=name,
                line={"color": color, "width": 2.5},
                hovertemplate="%{x:.2f} · %{y:.3f}",
            )
        _threshold(fig, threshold)
        x_title, y_title = "Decision threshold", "Metric"
    else:
        precision, recall, _ = precision_recall_curve(labels, scores, drop_intermediate=True)
        fig.add_scatter(
            x=recall,
            y=precision,
            name="Precision–recall",
            mode="lines",
            line={"color": TEAL, "width": 2.5, "shape": "hv"},
            hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}",
        )
        fig.add_hline(
            y=float(labels.mean()), line_dash="dot", line_color=CORAL, annotation_text="Prevalence"
        )
        predicted = scores >= threshold
        if predicted.any():
            tp = int(labels[predicted].sum())
            fig.add_scatter(
                x=[tp / labels.sum()],
                y=[tp / predicted.sum()],
                name=f"Threshold {threshold:.2f}",
                mode="markers",
                marker={"color": CORAL, "size": 10},
            )
        x_title, y_title = "Recall", "Precision"
    _layout(fig, 310)
    fig.update_xaxes(title=x_title, range=[0, 1])
    fig.update_yaxes(title=y_title, range=[-0.025, 1.025])
    st.plotly_chart(fig, theme=None, width="stretch", config=PLOT_CONFIG, key="lab_curve")
