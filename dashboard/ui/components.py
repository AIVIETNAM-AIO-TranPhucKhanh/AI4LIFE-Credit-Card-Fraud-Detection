# Kết xuất tiêu đề, thẻ KPI, ma trận nhầm lẫn và các trạng thái dùng chung.
from hashlib import blake2s
from html import escape

import streamlit as st

from dashboard.services.analytics import Metrics
from dashboard.services.model_service import Model


def widget_id(*parts: object) -> str:
    return blake2s(repr(parts).encode(), digest_size=9).hexdigest()


def icon(name: str) -> str:
    return f'<span class="mi" aria-hidden="true">{escape(name)}</span>'


def page_header(title: str, source: str | None, model: Model, threshold: float) -> None:
    source_meta = f"<span>{icon('database')}{escape(source)}</span>" if source else ""
    st.html(
        '<header class="page-head"><div class="mobile-brand">AI4LIFE <span>/</span> Card fraud detection</div>'
        f'<h1>{escape(title)}</h1><div class="context-line">{source_meta}'
        f"<span>{icon('model_training')}{escape(model.name)}</span>"
        f"<span>{icon('tune')}Threshold {threshold:.2f}</span></div></header>"
    )


def section(title: str, subtitle: str = "", *, anchor: str | None = None) -> None:
    target = f' id="{escape(anchor)}" tabindex="-1"' if anchor else ""
    description = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    st.html(f'<div class="section-head"><h2{target}>{escape(title)}</h2>{description}</div>')


def empty_state(title: str, detail: str, symbol: str = "info") -> None:
    st.html(
        f'<div class="empty-state">{icon(symbol)}<div><strong>{escape(title)}</strong>'
        f"<p>{escape(detail)}</p></div></div>"
    )


def metric_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def score_text(score: float) -> str:
    # Phân biệt điểm gần sát với điểm đúng bằng 0 hoặc 1 dù giao diện chỉ hiện bốn chữ số thập phân.
    if 0 < score < 0.0001:
        return "<0.0001"
    if 0.9999 < score < 1:
        return ">0.9999"
    return f"{score:.4f}"


def kpis(metrics: Metrics) -> None:
    rate = metrics.flagged / metrics.total
    label_count = f"{metrics.labeled:,} labeled" if metrics.labeled else "No ground-truth labels"
    notes = (
        ("Transactions scanned", f"{metrics.total:,}", label_count, "credit_card"),
        ("Flagged for review", f"{metrics.flagged:,}", f"{rate:.2%} of transactions", "flag"),
        ("Flagged amount", f"{metrics.amount:,.2f}", "In source amount units", "payments"),
        (
            "F1-score",
            metric_text(metrics.f1),
            f"Average precision {metric_text(metrics.ap)}"
            if metrics.labeled
            else "Requires labeled transactions",
            "query_stats",
        ),
    )
    cards = []
    for label, value, note, symbol in notes:
        card = (
            f'<div class="kpi-label">{icon(symbol)}{label}</div><strong class="kpi-value">{value}</strong>'
            f'<div class="kpi-note">{note}</div>'
        )
        if symbol == "flag":
            cards.append(
                f'<a class="kpi kpi-alerts" href="#alert-queue" target="_self" '
                f'aria-label="Open alert queue, {metrics.flagged:,} flagged transactions">{card}'
                f'<span class="queue-shortcut">{icon("list_alt")}View queue</span></a>'
            )
        else:
            cards.append(f'<div class="kpi">{card}</div>')
    st.html(f'<div class="kpi-grid">{"".join(cards)}</div>')


def confusion(metrics: Metrics) -> None:
    coverage = (
        f"{metrics.labeled:,} labeled transactions"
        if metrics.labeled == metrics.total
        else f"{metrics.labeled:,} of {metrics.total:,} transactions labeled"
    )
    section("Detection outcomes", f"Confusion matrix · {coverage}")
    if not metrics.labeled:
        empty_state(
            "No ground-truth labels",
            "Add a binary label column to compare alerts with actual fraud.",
            "fact_check",
        )
        return
    actual_frauds = metrics.tp + metrics.fn
    recall = f"{metrics.recall:.1%}" if metrics.recall is not None else "—"
    precision = f"{metrics.precision:.1%}" if metrics.precision is not None else "—"
    st.html(
        f'<div class="capture"><strong>{recall}</strong><div><b>Fraud caught</b>'
        f"<span>{metrics.tp:,} of {actual_frauds:,} labeled frauds</span></div></div>"
        '<table class="outcomes" aria-label="Confusion matrix, actual labels versus predicted decisions">'
        '<thead><tr><th scope="col">Actual label</th><th scope="col">Below threshold</th>'
        '<th scope="col">Flagged</th></tr></thead><tbody>'
        f'<tr><th scope="row">Legitimate</th><td title="True negatives">{metrics.tn:,}</td>'
        f'<td class="false-alert" title="False positives">{metrics.fp:,}</td></tr>'
        f'<tr><th scope="row">Fraud</th><td class="missed" title="False negatives">{metrics.fn:,}</td>'
        f'<td class="caught" title="True positives">{metrics.tp:,}</td></tr></tbody></table>'
        f'<div class="outcome-foot">Confirmed fraud among labeled alerts <b>{precision}</b></div>'
    )


def risk_meter(score: float, threshold: float) -> None:
    flagged = score >= threshold
    decision = "Flagged for review" if flagged else "Below threshold"
    st.html(
        f'<div class="assessment {"is-flagged" if flagged else ""}">'
        f'<div class="decision-status">{icon("flag" if flagged else "check_circle")}{decision}</div>'
        f'<div class="score-readout"><strong>{escape(score_text(score))}</strong><span>Risk score</span></div>'
        f'<div class="score-track" aria-hidden="true"><i style="width:{score:.4%}"></i>'
        f'<b style="left:{threshold:.4%}"></b></div>'
        f'<div class="score-scale"><span>0</span><b>Threshold {threshold:.2f}</b><span>1</span></div></div>'
    )
