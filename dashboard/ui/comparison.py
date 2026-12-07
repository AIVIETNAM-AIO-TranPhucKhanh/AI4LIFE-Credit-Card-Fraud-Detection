# Hiển thị trang chính với bộ chọn phạm vi, bảng xếp hạng và biểu đồ của Core.
from collections import Counter
from html import escape

import streamlit as st

from dashboard.services.comparison import (
    METRICS,
    MODEL_NAMES,
    Candidate,
    Scope,
    comparison_catalog,
    metric_value,
)
from dashboard.ui.comparison_charts import (
    PALETTE,
    comparison_bars,
    fold_comparison,
    precision_recall,
)
from dashboard.ui.components import empty_state, icon, section, widget_id
from dashboard.ui.sidebar import DASHBOARD_PAGE
from src.evaluation.core import BUDGETS

DATASET_NAMES = {"ulb": "ULB", "sparkov": "Sparkov", "ieee-cis": "IEEE-CIS"}
METRIC_COLUMNS = {
    "AP": (64, "%.4f", "Average precision across the full precision–recall curve."),
    "AP lift": (77, "%.2f×", "Average precision divided by fraud prevalence."),
    "Recall@K": (
        88,
        "percent",
        "Share of all fraud cases in the K highest-ranked transactions.",
    ),
    "Precision@K": (
        102,
        "percent",
        "Share of the K highest-ranked transactions labeled as fraud.",
    ),
    "Fraud Amount Recall@K": (
        164,
        "percent",
        "Share of total fraud amount in the K highest-ranked transactions.",
    ),
}


def _split_label(scope: Scope) -> str:
    if scope.split == "train":
        return "Train (in-sample)"
    return (
        "Validation · overlap quarantine"
        if scope.cohort == "quarantine"
        else "Validation"
    )


def _choose_scope(
    catalog: dict[Scope, dict[str, Candidate]],
) -> tuple[Scope, list[Candidate]]:
    data, evaluation, features = st.columns(3)
    dataset = data.selectbox(
        "Dataset",
        sorted({scope.dataset for scope in catalog}),
        format_func=DATASET_NAMES.__getitem__,
        key="comparison_dataset",
    )
    matching = sorted(
        (scope for scope in catalog if scope.dataset == dataset),
        key=lambda scope: (
            scope.split != "validation",
            scope.cohort != "quarantine",
            scope.manifest_sha256,
            scope.profile,
        ),
    )
    sets = {
        (scope.split, scope.manifest_sha256): _split_label(scope) for scope in matching
    }
    counts = Counter(sets.values())
    split, digest = evaluation.selectbox(
        "Evaluation set",
        list(sets),
        format_func=lambda key: (
            sets[key] if counts[sets[key]] == 1 else f"{sets[key]} · {key[1][:8]}"
        ),
        key=f"comparison_split_{dataset}",
    )
    profiles = {
        scope.profile: scope
        for scope in matching
        if (scope.split, scope.manifest_sha256) == (split, digest)
    }
    profile = features.selectbox(
        "Feature profile",
        list(profiles),
        key=f"comparison_profile_{widget_id(dataset, split, digest)}",
    )
    scope = profiles[profile]
    versions = sorted(
        catalog[scope],
        key=lambda version: (
            list(MODEL_NAMES).index(catalog[scope][version].name),
            version,
        ),
    )
    selected = st.multiselect(
        "Model versions",
        versions,
        default=versions,
        format_func=lambda version: catalog[scope][version].label,
        key=f"comparison_models_{widget_id(scope)}",
        help="Versions with a verified Core bundle and a report for this exact evaluation set.",
    )
    return scope, [catalog[scope][version] for version in selected]


def _scope_summary(scope: Scope) -> None:
    context = (
        ("database", DATASET_NAMES[scope.dataset]),
        ("calendar_month", _split_label(scope)),
        ("account_tree", scope.profile),
    )
    stats = (
        ("credit_card", "Transactions", f"{scope.rows:,}"),
        ("flag", "Fraud cases", f"{scope.fraud_cases:,}"),
        ("percent", "Fraud rate", f"{scope.fraud_cases / scope.rows:.3%}"),
    )
    badges = "".join(
        f"<span>{icon(symbol)}{escape(value)}</span>" for symbol, value in context
    )
    cards = "".join(
        f'<div class="kpi"><div class="kpi-label">{icon(symbol)}{label}</div>'
        f'<strong class="kpi-value">{value}</strong></div>'
        for symbol, label, value in stats
    )
    st.html(
        f'<div class="comparison-scope"><div class="context-line">{badges}</div>'
        f'<div class="kpi-grid comparison-kpis" aria-label="Evaluation set overview">{cards}</div></div>'
    )


def _ranking(candidates: list[Candidate]) -> tuple[list[Candidate], str, float]:
    with st.container(border=True, key="panel_comparison_ranking"):
        section("Model ranking")
        controls = st.columns([1, 1])
        budget = controls[0].radio(
            "Review budget",
            BUDGETS,
            format_func=lambda value: f"{value * 100:g}%",
            horizontal=True,
            key="comparison_budget",
        )
        metric = controls[1].selectbox(
            "Rank by", list(METRICS), key="comparison_metric"
        )

        values = {
            row.version: metric_value(row.metrics, metric, budget) for row in candidates
        }
        ranked = sorted(
            candidates,
            key=lambda row: (
                values[row.version] is None,
                -(values[row.version] or 0),
                row.label,
            ),
        )
        k = ranked[0].metrics["budgets"][str(budget)]["k"]
        st.html(
            f'<div class="comparison-budget"><b>K = {k:,}</b>'
            "<span>Transactions available for manual review at this budget</span></div>"
        )
        table = [
            {
                "Rank": rank,
                "Model": MODEL_NAMES[row.name],
                "Version": row.version,
                **{name: metric_value(row.metrics, name, budget) for name in METRICS},
            }
            for rank, row in enumerate(ranked, 1)
        ]
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Rank": st.column_config.NumberColumn(width=54),
                "Model": st.column_config.TextColumn(width=147),
                "Version": st.column_config.TextColumn(width=217),
                **{
                    name: st.column_config.NumberColumn(
                        width=width, format=fmt, help=help_text
                    )
                    for name, (width, fmt, help_text) in METRIC_COLUMNS.items()
                },
            },
            key="comparison_ranking",
        )
        with st.expander("Fixed-threshold alerts"):
            st.caption(
                "Each model uses its registered validation threshold. Alerts are counted on the selected set."
            )
            st.dataframe(
                [
                    {
                        "Model": MODEL_NAMES[row.name],
                        "Version": row.version,
                        "Threshold": repr(row.metrics["threshold"]),
                        "Alerts": row.metrics["n_alerts"],
                    }
                    for row in ranked
                ],
                hide_index=True,
                width="stretch",
                key="comparison_alerts",
            )
    return ranked, metric, budget


def render() -> None:
    st.html(
        '<header class="page-head comparison-heading">'
        '<div class="mobile-brand">AI4LIFE <span>/</span> Card fraud detection</div>'
        f"<h1>{DASHBOARD_PAGE}</h1><p>Compare registered Core models on the same transactions.</p></header>"
    )
    try:
        catalog = comparison_catalog()
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    if not catalog:
        empty_state(
            "No Core comparisons available",
            "Complete a Core training run with registered bundles and a validation report to compare models here.",
            "leaderboard",
        )
        return

    with st.container(border=True, key="panel_comparison_setup"):
        section("Evaluation setup")
        scope, candidates = _choose_scope(catalog)
    _scope_summary(scope)
    if not candidates:
        empty_state(
            "Choose model versions",
            "Select one or more versions to view their Core results.",
            "checklist",
        )
        return

    ranked, metric, budget = _ranking(candidates)
    names = Counter(row.name for row in candidates)
    labels = {
        row.version: MODEL_NAMES[row.name] if names[row.name] == 1 else row.label
        for row in candidates
    }
    colors = {
        version: PALETTE[index % len(PALETTE)]
        for index, version in enumerate(sorted(catalog[scope]))
    }
    left, right = st.columns(2)
    with left.container(border=True, key="panel_comparison_bars"):
        comparison_bars(ranked, metric, budget, labels, colors)
    with right.container(border=True, key="panel_comparison_pr"):
        precision_recall(ranked, scope.fraud_cases / scope.rows, labels, colors)
    fold_comparison(candidates, metric, budget, labels, colors)
