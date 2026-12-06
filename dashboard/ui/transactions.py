# Hiển thị hàng đợi cảnh báo, bộ lọc, xuất CSV và chi tiết giao dịch.
import math
from functools import partial
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.services.analytics import CRITICAL_SCORE, alert_queue
from dashboard.services.data_service import LABELS, Dataset, transaction_ids
from dashboard.services.model_service import Model
from dashboard.ui.components import (
    empty_state,
    risk_meter,
    score_text,
    section,
    widget_id,
)
from dashboard.ui.sidebar import set_threshold


def feature_table(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"Feature": row.index, "Value": ["" if pd.isna(v) else str(v) for v in row]})


def _priority_style(value: str) -> str:
    if value == "Critical":
        return "color: #8e3548; background-color: #f9e5e9; font-weight: 650"
    return "color: #7f4a28; background-color: #f9ebdc; font-weight: 650"


@st.dialog("Transaction details", width="large")
def _inspect(dataset: Dataset, model: Model, index: int, score: float, threshold: float) -> None:
    row = dataset.frame.iloc[index]
    if not dataset.allows_evaluation:
        row = row.drop(labels=list(LABELS), errors="ignore")
    tx_id = transaction_ids(dataset, pd.Index([index])).iloc[0]
    fields = dataset.fields
    priority = "Critical" if score >= CRITICAL_SCORE else "Elevated"
    st.html(
        f'<div class="record-title"><strong>{escape(str(tx_id))}</strong>'
        f'<span class="priority {priority.lower()}">{priority}</span></div>'
    )
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        risk_meter(score, threshold)
    with right:
        facts = [("Amount", f"{row[fields.amount]:,.2f}"), ("Source row", f"{index + 1:,}")]
        if fields.time and pd.notna(row[fields.time]):
            facts.append(("Transaction time", str(row[fields.time])))
        if dataset.allows_evaluation and fields.label and pd.notna(row[fields.label]):
            facts.append(("Actual label", "Fraud" if row[fields.label] == 1 else "Legitimate"))
        st.html(
            '<dl class="record-facts">'
            + "".join(f"<div><dt>{name}</dt><dd>{escape(value)}</dd></div>" for name, value in facts)
            + "</dl>"
        )
    st.caption(f"{dataset.name} · {model.name}")
    key = widget_id(dataset.token, index)
    with st.expander(f"Source features ({len(row)})", expanded=True):
        query = st.text_input(
            "Find a feature",
            placeholder="Search field names",
            icon=":material/search:",
            key=f"find_feature_{key}",
            label_visibility="collapsed",
        ).strip()
        features = feature_table(row)
        features = features[features["Feature"].str.contains(query, case=False, regex=False)]
        if len(features):
            st.dataframe(
                features, hide_index=True, width="stretch", height=min(250, 40 + 35 * len(features))
            )
        else:
            st.caption("No field matches this search.")
    with st.expander("Investigation log"):
        empty_state("No entries yet", "Reviewer notes and model explanations will appear here.", "history")


def _request_row(grid_key: str, request_key: str, indices: tuple) -> None:
    # Đổi vị trí ô trên trang hiện tại thành chỉ số hàng trong dữ liệu nguồn.
    cells = st.session_state[grid_key]["selection"]["cells"]
    if cells:
        position, _column = cells[0]
        st.session_state[request_key] = int(indices[position])


def _clear_filters(token: str) -> None:
    st.session_state[f"search_{token}"] = ""
    st.session_state[f"filter_{token}"] = "All alerts"


def review(
    dataset: Dataset,
    scores: np.ndarray,
    model: Model,
    threshold: float,
    compact: bool,
    scope: str,
    *,
    adjustable: bool = True,
) -> None:
    rows = alert_queue(dataset, scores, threshold)
    token = widget_id(scope, dataset.token, model)
    with st.container(border=True, key=f"panel_review_{scope}"):
        title, export = st.columns([2.8, 1], gap="small", vertical_alignment="center")
        with title:
            section(
                "Alert queue",
                "Select any cell to see the transaction’s risk score and source features."
                if len(rows)
                else "",
                anchor="alert-queue",
            )
        if rows.empty:
            best = float(np.max(scores))
            if not adjustable:
                empty_state(
                    f"No alerts at {threshold:.2f}",
                    f"The highest score is {score_text(best)}.",
                    "filter_alt",
                )
                return
            # Chọn ngưỡng cao nhất theo bước 0,01 mà ít nhất một giao dịch đạt được.
            cutoff = next(i / 100 for i in range(100, -1, -1) if i / 100 <= best)
            count = int((scores >= cutoff).sum())
            empty_state(
                f"No alerts at {threshold:.2f}",
                f"The highest score is {score_text(best)}. At {cutoff:.2f}, "
                f"{count:,} {'transaction' if count == 1 else 'transactions'} would be flagged.",
                "filter_alt",
            )
            st.button(
                f"Set threshold to {cutoff:.2f}",
                key=f"widen_{token}",
                on_click=set_threshold,
                args=(cutoff,),
            )
            return

        search, severity = st.columns([2.2, 1], gap="small")
        placeholder = "Search ID or merchant" if "Merchant" in rows else "Search transaction ID"
        query = search.text_input(
            "Search transactions",
            placeholder=placeholder,
            icon=":material/search:",
            label_visibility="collapsed",
            key=f"search_{token}",
        ).strip()
        level = severity.selectbox(
            "Risk level",
            ["All alerts", "Critical", "Elevated"],
            format_func=lambda x: "All risk levels" if x == "All alerts" else x,
            label_visibility="collapsed",
            key=f"filter_{token}",
        )
        filtered = rows if level == "All alerts" else rows[rows["Priority"] == level]
        if query:
            matches = filtered["Transaction"].str.contains(query, case=False, regex=False, na=False)
            if "Merchant" in filtered:
                matches |= (
                    filtered["Merchant"]
                    .astype("string")
                    .str.contains(query, case=False, regex=False, na=False)
                )
            filtered = filtered[matches]
        count = len(filtered)
        export.download_button(
            "Export alerts",
            data=lambda: filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="high-risk-transactions.csv",
            mime="text/csv",
            key=f"csv_{token}",
            icon=":material/download:",
            help="Download all matching rows as a CSV.",
            on_click="ignore",
            disabled=not count,
        )
        if not count:
            empty_state(
                "No matching alerts",
                f"The queue contains {len(rows):,} alerts before these filters.",
                "search_off",
            )
            st.button("Clear filters", key=f"clear_{token}", on_click=_clear_filters, args=(token,))
            return

        page_size = 8
        pages = math.ceil(count / page_size)
        row_key = widget_id(token, threshold, query, level)
        table_slot = st.empty()
        foot, action, pager = st.columns([1.5, 1.25, 1], gap="small", vertical_alignment="center")
        page = 1
        if pages > 1:
            page = pager.number_input(
                f"Page of {pages:,}", min_value=1, max_value=pages, step=1, key=f"page_{row_key}"
            )
        start = (page - 1) * page_size
        chunk = filtered.iloc[start : start + page_size]
        grid_key = f"alerts_{row_key}_{page}"
        request_key = f"inspect_{token}"
        styled = chunk.style.map(_priority_style, subset=["Priority"]).format(
            {"Risk score": score_text, "Amount": "{:,.2f}"}
        )
        row_height = 34 if compact else 46
        order = [
            "Transaction",
            "Priority",
            "Risk score",
            "Amount",
            *(c for c in ("Time", "Merchant") if c in chunk),
        ]
        event = table_slot.dataframe(
            styled,
            column_order=order,
            key=grid_key,
            selection_mode="single-cell",
            on_select=partial(_request_row, grid_key, request_key, tuple(chunk.index)),
            hide_index=True,
            width="stretch",
            height=(len(chunk) + 1) * row_height + 6,
            row_height=row_height,
        )
        foot.caption(
            "1 matching alert"
            if count == 1
            else f"{start + 1:,}–{start + len(chunk):,} of {count:,} matching alerts"
        )
        selected = event.selection.cells
        if action.button(
            "Inspect selected" if selected else "Inspect first row",
            key=f"inspect_button_{token}",
            icon=":material/visibility:",
        ):
            position = selected[0][0] if selected else 0
            st.session_state[request_key] = int(chunk.index[position])
        requested = st.session_state.pop(request_key, None)
        if requested is not None and requested in chunk.index:
            _inspect(dataset, model, requested, float(scores[requested]), threshold)
