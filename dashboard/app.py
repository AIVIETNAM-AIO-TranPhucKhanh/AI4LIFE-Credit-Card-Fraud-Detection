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
available = {m["model_version"]: m for m in models if m["dataset"] == dataset}
choices = sorted(available, key=lambda key: not available[key].get("is_default", False))
version = right.selectbox("Model version", choices, on_change=clear_decisions)
entry = available[version]
if entry.get("validation_ap") is not None:
    st.caption(
        f"Validation AP {entry['validation_ap']:.4f} · ROC AUC {entry['validation_roc_auc']:.4f}"
        if entry.get("validation_roc_auc") is not None
        else f"Validation AP {entry['validation_ap']:.4f}"
    )
with st.expander("Required transaction fields"):
    st.code(", ".join(entry["raw_fields"]), language=None)

mode = st.radio(
    "Input",
    ["Single transaction", "Batch CSV", "Chronological replay"],
    horizontal=True,
    on_change=clear_decisions,
)
if mode == "Single transaction":
    st.caption(
        "Each request starts with empty history. Use exact string identifiers for cards."
    )
    record = st.text_area(
        "Unlabelled transaction JSON", height=150, on_change=clear_decisions
    )
    ready = bool(record.strip())
else:
    st.caption(
        "Up to 1,000 unlabelled rows and 2 MiB. Sparkov and replay require event-time order. History carries forward within this file."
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
        if mode == "Single transaction":
            # Keep exact integer digits and let the API reject duplicate JSON keys.
            body = (
                '{"dataset":'
                + json.dumps(dataset)
                + ',"version":'
                + json.dumps(version)
                + ',"transaction":'
                + record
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
    threshold.metric("Applied threshold", f"{shown[0]['applied_threshold']:.6g}")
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
