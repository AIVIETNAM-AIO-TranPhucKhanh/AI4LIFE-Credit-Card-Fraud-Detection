"""Streamlit dashboard over the local AI4LIFE HTTP API."""

import json
import os
from http.client import HTTPConnection
from urllib.parse import urlencode

import streamlit as st


def api(path, payload=None, content_type="application/json"):
    connection = HTTPConnection(
        "127.0.0.1", int(os.getenv("AI4LIFE_API_PORT", "8000")), timeout=60
    )
    try:
        method = "GET" if payload is None else "POST"
        connection.request(
            method, path, body=payload, headers={"Content-Type": content_type}
        )
        response = connection.getresponse()
        if response.status >= 400:
            detail = json.loads(response.read()).get("detail", "Request failed.")
            raise ValueError(detail)
        return json.loads(response.read())
    finally:
        connection.close()


def clear_decisions():
    st.session_state.pop("decisions", None)
    st.session_state.pop("visible", None)


st.set_page_config(page_title="AI4LIFE · Transaction review", layout="wide")
st.title("Transaction review")
try:
    models = api("/models")
except (OSError, ValueError):
    st.error("Start the local AI4LIFE API to connect the dashboard.")
    st.stop()
if not models:
    st.info("Train and register a model before scoring transactions.")
    st.stop()

left, right = st.columns(2)
dataset = left.selectbox(
    "Dataset", sorted({m["dataset"] for m in models}), on_change=clear_decisions
)
modes = ["Single transaction", "Batch CSV", "Chronological replay"]
if dataset == "sparkov":
    modes.insert(1, "Single with event history")
mode = st.radio("Input", modes, horizontal=True, on_change=clear_decisions)
single = mode.startswith("Single")
with_history = mode == "Single with event history"
replay = mode == "Chronological replay"
profile = (
    ("sparkov-history-v2" if with_history or replay else "sparkov-cold-v1")
    if dataset == "sparkov"
    else None
)
available = {
    m["model_version"]: m
    for m in models
    if m["dataset"] == dataset and (profile is None or m["feature_profile"] == profile)
}
if not available:
    st.info("Register a compatible model for this input mode.")
    st.stop()
choices = sorted(available, key=lambda key: not available[key].get("is_default", False))
version = right.selectbox("Model version", choices, on_change=clear_decisions)
entry = available[version]
evaluation = entry.get("validation")
if evaluation:
    st.subheader("Offline validation")
    context = evaluation.get("context", "Historical registered evaluation")
    cohort = evaluation.get("cohort", "unspecified")
    st.caption(
        f"{context.capitalize()} · Cohort: {cohort} · {evaluation.get('rows', 0):,} transactions"
    )
    if profile == "sparkov-history-v2":
        st.caption(
            "Validation carried forward training history. Scores with shorter supplied histories can differ."
        )
    if entry.get("validation_ap") is not None:
        st.write(
            f"AP {entry['validation_ap']:.4f} · ROC AUC {entry['validation_roc_auc']:.4f}"
            if entry.get("validation_roc_auc") is not None
            else f"AP {entry['validation_ap']:.4f}"
        )
    table = []
    for fraction, row in sorted(
        evaluation["budgets"].items(), key=lambda item: float(item[0])
    ):
        table.append(
            {
                "Budget": f"{float(fraction):.1%}",
                "K": row["k"],
                "Recall@K": row["recall"],
                "Precision@K": row["precision"],
                "Fraud amount recall@K": row["fraud_amount_recall"],
            }
        )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(format="percent")
            for name in ("Recall@K", "Precision@K", "Fraud amount recall@K")
        },
    )
    st.write(
        f"Fixed threshold: {evaluation.get('n_alerts', 0):,} alerts "
        f"({evaluation.get('alert_rate', 0):.2%}) · {evaluation.get('fp', 0):,} false alerts"
    )
    st.caption(
        "Top-K ranks the whole validation cohort. Fixed-threshold workload is measured separately."
    )
with st.expander("Required transaction fields"):
    st.code(", ".join(entry["raw_fields"]), language=None)

if single:
    record = st.text_area(
        "Unlabelled transaction JSON", height=150, on_change=clear_decisions
    )
    history = ""
    if with_history:
        history = st.text_area(
            "Earlier events for this card (JSON array)", on_change=clear_decisions
        )
    ready = bool(record.strip()) and (bool(history.strip()) or not with_history)
else:
    st.caption(
        "Up to 1,000 unlabelled rows and 2 MiB. Replay requires event-time order."
        if replay
        else "Up to 1,000 unlabelled rows and 2 MiB. Batch scores each row independently."
    )
    upload = st.file_uploader(
        "Transaction CSV", type=["csv"], max_upload_size=2, on_change=clear_decisions
    )
    ready = upload is not None

if st.button(
    "Start replay" if mode == "Chronological replay" else "Score",
    type="primary",
    disabled=not ready,
):
    clear_decisions()
    try:
        if single:
            # Keep exact integer digits and let the API reject duplicate JSON keys.
            body = (
                '{"dataset":'
                + json.dumps(dataset)
                + ',"version":'
                + json.dumps(version)
                + ',"transaction":'
                + record
                + (',"history":' + history if with_history else "")
                + "}"
            )
            rows = [api("/predict", body.encode("utf-8"))]
        else:
            query = urlencode(
                {
                    "dataset": dataset,
                    "version": version,
                    "replay": mode == "Chronological replay",
                }
            )
            rows = api("/predict/csv?" + query, upload.getvalue(), "text/csv")
        st.session_state.decisions = rows
        st.session_state.visible = 1 if mode == "Chronological replay" else len(rows)
    except (OSError, ValueError) as exc:
        st.error(str(exc) if isinstance(exc, ValueError) else "Local API unavailable.")

if st.session_state.get("decisions"):
    rows = st.session_state.decisions
    if st.session_state.visible < len(rows) and st.button("Next transaction"):
        st.session_state.visible += 1
    shown = rows[: st.session_state.visible]
    st.subheader("Decisions")
    count, alerts, threshold = st.columns(3)
    count.metric("Transactions shown", f"{len(shown):,} / {len(rows):,}")
    alerts.metric("Manual reviews", sum(row["review_alert"] for row in shown))
    threshold.metric("Applied threshold", repr(shown[0]["applied_threshold"]))
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_order=[
            "transaction_id",
            "risk_score",
            "decision",
            "dataset",
            "model_version",
        ],
    )
    st.download_button(
        "Export shown decisions",
        json.dumps(shown, indent=2),
        file_name="decisions.json",
        mime="application/json",
    )
