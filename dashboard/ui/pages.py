# Hiển thị tổng quan gian lận, kiểm tra đơn lẻ, quét hàng loạt và thử ngưỡng.
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.services.analytics import evaluate, labeled_scores, report, scored_csv
from dashboard.services.data_service import LABELS, Dataset, open_upload, validate
from dashboard.services.model_service import Model, score, score_dataset, score_rows
from dashboard.ui.charts import risk_histogram, threshold_plot, transaction_activity
from dashboard.ui.components import (
    confusion,
    empty_state,
    kpis,
    metric_text,
    page_header,
    risk_meter,
    section,
    widget_id,
)
from dashboard.ui.sidebar import FRAUD_OVERVIEW_PAGE, Controls, set_threshold
from dashboard.ui.transactions import feature_table, review
from src.preprocessing.sparkov import TIMESTAMP_COLUMN


def fraud_overview(dataset: Dataset, cfg: Controls) -> dict:
    page_header(FRAUD_OVERVIEW_PAGE, dataset.name, cfg.model, cfg.threshold)
    scores = score_dataset(cfg.model, dataset)
    metrics = evaluate(dataset, scores, cfg.threshold)
    kpis(metrics)
    left, right = st.columns([1.4, 1], gap="small")
    with left.container(border=True, key="panel_risk"):
        section("Transaction risk")
        view = None
        if dataset.fields.time:
            view = st.segmented_control(
                "Chart view",
                ["Score distribution", "Activity over time"],
                default="Score distribution",
                label_visibility="collapsed",
                key="risk_view",
            )
        if view == "Activity over time":
            transaction_activity(dataset, scores, cfg.threshold)
        else:
            risk_histogram(scores, cfg.threshold)
    with right.container(border=True, key="panel_matrix", height="stretch"):
        confusion(metrics)
    review(dataset, scores, cfg.model, cfg.threshold, cfg.compact, "dashboard")
    return report(dataset, cfg.model, cfg.threshold, metrics)


def _input_value(frame: pd.DataFrame, column: str, value):
    if pd.isna(value) or str(value).strip() == "":
        return np.nan
    if pd.api.types.is_bool_dtype(frame[column]):
        choices = {"true": True, "false": False, "1": True, "0": False}
        if str(value).lower() not in choices:
            raise ValueError(f"Enter true or false for {column}.")
        return choices[str(value).lower()]
    if pd.api.types.is_numeric_dtype(frame[column]):
        try:
            number = pd.to_numeric(value)
            if not np.isfinite(number):
                raise ValueError
            return number
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Enter a finite number for {column}.") from None
    if column == TIMESTAMP_COLUMN:
        try:
            pd.to_datetime(value, errors="raise")
        except (ValueError, TypeError):
            raise ValueError(f"Enter a valid date and time for {column}.") from None
    return str(value)


def single(dataset: Dataset, cfg: Controls) -> dict | None:
    threshold = cfg.scoring_threshold
    page_header("Single transaction check", dataset.name, cfg.model, threshold)
    source_key = widget_id(dataset.token)
    fields = dataset.fields
    prior = None
    if cfg.model.history:
        prior = st.file_uploader("Earlier transactions for this card", type="csv", key="single_history")
    inputs, result = st.columns([1.45, 1], gap="small")
    with inputs.container(border=True, key="panel_input"):
        section("Transaction inputs")
        mode = st.radio(
            "Starting values",
            ["Dataset row", "Blank transaction"],
            horizontal=True,
            key=f"mode_{source_key}",
        )
        position = 0
        if mode == "Dataset row":
            position = (
                st.number_input(
                    "Source row",
                    min_value=1,
                    max_value=len(dataset.frame),
                    value=1,
                    step=1,
                    key=f"row_{source_key}",
                )
                - 1
            )
        token = widget_id(source_key, mode, position)
        row = dataset.frame.iloc[position].drop(labels=list(LABELS), errors="ignore").copy()
        if mode == "Blank transaction":
            row = pd.Series(dict.fromkeys(row.index, None), dtype=object)
        other = row.drop(labels=[fields.amount, fields.time], errors="ignore")
        with st.form(f"single_form_{token}"):
            amount_col, time_col = st.columns(2)
            amount = amount_col.number_input(
                "Transaction amount",
                value=float(row[fields.amount] or 0),
                format="%.4f",
                help=f"Source column {fields.amount}, in the dataset's original units.",
                key=f"amt_{token}",
            )
            time_value = None
            if fields.time:
                original = row[fields.time]
                is_date = fields.time == TIMESTAMP_COLUMN
                time_value = time_col.text_input(
                    "Transaction date and time" if is_date else "Time (seconds)",
                    "" if pd.isna(original) else str(original),
                    key=f"time_{token}",
                    placeholder="YYYY-MM-DD HH:MM:SS" if is_date else "e.g. 120",
                )
            values = feature_table(other)
            if len(values):
                with st.expander(f"Additional features ({len(values)})"):
                    values = st.data_editor(
                        values,
                        disabled=["Feature"],
                        hide_index=True,
                        width="stretch",
                        height=min(300, 39 + 35 * len(values)),
                        key=f"editor_{token}",
                    )
            submitted = st.form_submit_button(
                "Check transaction", type="primary", icon=":material/troubleshoot:"
            )
    if submitted:
        # Gắn kết quả với nguồn và hàng đã gửi để giao diện luôn hiển thị đúng giao dịch.
        st.session_state.pop("checked_transaction", None)
        edited = {
            col: _input_value(dataset.frame, col, val)
            for col, val in values.itertuples(index=False, name=None)
        }
        edited[fields.amount] = amount
        if fields.time:
            edited[fields.time] = _input_value(dataset.frame, fields.time, time_value)
        frame, single_fields = validate(pd.DataFrame([edited], columns=row.index))
        st.session_state.checked_transaction = (
            token,
            Dataset("Single transaction", token, frame, single_fields),
        )
    checked = st.session_state.get("checked_transaction")
    with result.container(border=True, key="panel_decision"):
        section("Risk assessment")
        if checked is None or checked[0] != token:
            empty_state(
                "Ready to check",
                "Enter the transaction details, then select Check transaction.",
                "credit_score",
            )
            return None
        sample = checked[1]
        if cfg.model.demo:
            values = score(cfg.model, sample.frame, sample.fields)
        else:
            if cfg.model.history and prior is None:
                st.info("Upload earlier transactions for this card to score with the history model.")
                return None
            history = open_upload(prior.name, prior.getvalue()).frame if prior is not None else None
            decision = score_rows(cfg.model, sample.frame, sample.fields, history=history)[0]
            threshold = decision["applied_threshold"]
            values = np.array([decision["risk_score"]])
            st.caption(cfg.model.score_description)
        risk_meter(float(values[0]), threshold)
        st.caption(f"Submitted amount {sample.frame[fields.amount].iat[0]:,.2f} · Source amount units")
        return report(sample, cfg.model, threshold, evaluate(sample, values, threshold))


def batch(active: Dataset | None, cfg: Controls) -> dict | None:
    threshold = cfg.scoring_threshold
    page_header("Batch fraud scan", None, cfg.model, threshold)
    dataset = active
    with st.container(border=True, key="panel_batch_source"):
        section("Choose transactions")
        mode = st.radio(
            "Batch source", ["Upload CSV", "Active dataset"], horizontal=True, key="batch_source"
        )
        if mode == "Upload CSV":
            uploaded = st.file_uploader(
                "Upload a transaction CSV",
                type="csv",
                key="batch_upload",
                label_visibility="collapsed",
            )
            dataset = open_upload(uploaded.name, uploaded.getvalue()) if uploaded is not None else None
            st.caption(
                "CSV uploads are for scoring only. Provide an amount column and the selected model’s "
                "input fields. The scan ignores fraud labels and uses the threshold at submission."
            )
            if active is not None:
                st.download_button(
                    "Get example CSV",
                    active.frame.head(5)
                    .drop(columns=list(LABELS), errors="ignore")
                    .to_csv(index=False)
                    .encode("utf-8-sig"),
                    file_name="transactions-example.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="example_csv",
                    on_click="ignore",
                    type="tertiary",
                )
        if dataset is not None:
            st.caption(f"{dataset.name} · {len(dataset.frame):,} transactions ready to scan")
            if cfg.model.history:
                st.caption(
                    "History models use only earlier rows in this scan. Supply rows in event-time order."
                )
        elif mode == "Active dataset":
            empty_state(
                "Choose a workspace dataset", "Use the Dataset control in the right-hand menu.", "database"
            )
        submitted = st.button(
            "Run fraud scan",
            key="run_batch",
            type="primary",
            icon=":material/document_scanner:",
            disabled=dataset is None,
        )
    if dataset is None:
        return None
    token = widget_id(dataset.token, cfg.model)
    if submitted:
        st.session_state.batch_run = (token, threshold)
    run = st.session_state.get("batch_run")
    if not run or run[0] != token:
        return None
    if not dataset.allows_evaluation:
        # Giữ ngưỡng đã gửi cho lần chấm CSV. Thay đổi thanh trượt chỉ áp dụng cho lần chạy tiếp theo.
        threshold = run[1]
    scores = score_dataset(cfg.model, dataset)
    metrics = evaluate(dataset, scores, threshold)
    summary, export = st.columns([2.4, 1], gap="small", vertical_alignment="center")
    with summary:
        section(
            "Scan results",
            f"{dataset.name} · {metrics.total:,} transactions scored · Threshold {threshold:.2f}",
        )
    export.download_button(
        "Download all scored rows",
        data=lambda: scored_csv(dataset, scores, threshold, cfg.model),
        file_name="scored-transactions.csv",
        mime="text/csv",
        key="all_scored",
        icon=":material/download:",
        on_click="ignore",
    )
    kpis(metrics)
    review(
        dataset,
        scores,
        cfg.model,
        threshold,
        cfg.compact,
        "batch",
        adjustable=dataset.allows_evaluation and cfg.model.demo,
    )
    return report(dataset, cfg.model, threshold, metrics)


def _apply_lab_threshold() -> None:
    set_threshold(st.session_state.lab_threshold)


def laboratory(dataset: Dataset, cfg: Controls, models: list[Model]) -> dict | None:
    page_header("Model & threshold lab", dataset.name, cfg.model, cfg.threshold)
    if not dataset.allows_evaluation:
        empty_state(
            "Choose development data", "Use a train split, a validation split or the synthetic demo."
        )
        return None
    with st.container(border=True, key="panel_operating_point"):
        section(
            "Decision threshold",
            "Adjust the threshold to see how many alerts each model raises and how many labeled frauds it detects.",
        )
        # Đồng bộ thanh trượt trong Lab khi người dùng đổi ngưỡng từ thanh bên.
        if st.session_state.get("lab_threshold") != cfg.threshold:
            st.session_state.lab_threshold = cfg.threshold
        st.slider(
            "Lab decision threshold",
            0.0,
            1.0,
            step=0.01,
            key="lab_threshold",
            on_change=_apply_lab_threshold,
            label_visibility="collapsed",
        )
    rows = []
    active = None
    with st.container(border=True, key="panel_comparison"):
        section(
            "Model comparison",
            f"All models use the same data and threshold ({cfg.threshold:.2f}). AP is average precision.",
        )
        for model in models:
            if not model.demo and model.dataset != dataset.fields.family.casefold():
                continue
            try:
                scores = score_dataset(model, dataset)
                metrics = evaluate(dataset, scores, cfg.threshold)
            except ValueError as error:
                st.warning(str(error))
                continue
            if model == cfg.model:
                active = (scores, metrics)
            rows.append(
                {
                    "Model": model.name,
                    "Alerts": metrics.flagged,
                    "Labeled": metrics.labeled,
                    "AP": metrics.ap,
                    "Precision": metrics.precision,
                    "Recall": metrics.recall,
                    "F1": metrics.f1,
                }
            )
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                key="model_comparison",
                column_config={
                    col: st.column_config.NumberColumn(format="%.3f")
                    for col in ("AP", "Precision", "Recall", "F1")
                },
            )
        with st.expander("How the demo models score"):
            st.write(
                "Amount baseline uses transaction value. Pattern baseline also uses available ULB PCA features or the Sparkov transaction hour."
            )
    if active is None:
        st.info("Select a model that can score this dataset to view its threshold analysis.")
        return None
    scores, metrics = active
    with st.container(border=True, key="panel_sweep"):
        section("Threshold analysis", f"{cfg.model.name} · {metrics.labeled:,} labeled transactions")
        labels, known = labeled_scores(dataset, scores)
        if len(np.unique(labels)) == 2:
            view = st.radio(
                "Curve", ["Threshold sweep", "Precision–recall curve"], horizontal=True, key="curve_view"
            )
            threshold_plot(labels, known, cfg.threshold, view)
            st.caption(
                f"At {cfg.threshold:.2f} · Precision {metric_text(metrics.precision)} · Recall {metric_text(metrics.recall)} · F1 {metric_text(metrics.f1)}"
            )
        else:
            empty_state(
                "Two labeled classes required",
                "Include both legitimate (0) and fraud (1) examples to draw the evaluation curves.",
            )
    return report(dataset, cfg.model, cfg.threshold, metrics)
