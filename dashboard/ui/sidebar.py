# Tạo thanh điều khiển bên phải để chọn trang, dữ liệu, mô hình và ngưỡng.
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from dashboard.services.data_service import DEMO_SOURCE
from dashboard.services.model_service import Model

PAGES = {
    "Dashboard": "space_dashboard",
    "Single Transaction Check": "credit_score",
    "Batch Fraud Scan": "stacks",
    "Model & Threshold Lab": "science",
}


@dataclass
class Controls:
    page: str
    source: str
    model: Model
    threshold: float
    compact: bool
    export_slot: object

    @property
    def scoring_threshold(self) -> float:
        return self.threshold if self.model.threshold is None else self.model.threshold


def _go(page: str) -> None:
    st.session_state.page = page


def set_threshold(value: float) -> None:
    st.session_state.threshold = value


def _group(title: str) -> None:
    st.html(f'<div class="rail-group">{title}</div>')


def sidebar(sources: list[str], models: list[Model]) -> Controls:
    page = st.session_state.setdefault("page", "Dashboard")
    with st.sidebar:
        st.html(Path(__file__).with_name("sidebar_header.html"), unsafe_allow_javascript=True)
        _group("MAIN")
        for index, (name, symbol) in enumerate(PAGES.items()):
            st.button(
                name,
                icon=f":material/{symbol}:",
                width="stretch",
                key=f"nav_{index}",
                type="primary" if name == page else "secondary",
                on_click=_go,
                args=(name,),
            )
        _group("DATA &amp; MODEL CONFIG")
        source = st.selectbox("Dataset", [*sources, DEMO_SOURCE], key="source")
        model = st.selectbox(
            "Scoring model",
            models,
            format_func=lambda x: x.name,
            key="active_model",
            help="Demo baselines give illustrative risk scores. Trained models come from the Core Engine registry.",
        )
        threshold = st.slider(
            "Decision threshold",
            0.00,
            1.00,
            0.50,
            0.01,
            key="threshold",
            help="Use this threshold for development analysis and demo scoring. Registered models use their bundle threshold for single and batch inference.",
        )
        if model.demo:
            st.caption("Demo scores rank relative risk on a 0–1 scale.")
        _group("SETTINGS")
        compact = st.toggle("Compact table rows", value=True, key="compact")
        export_slot = st.empty()
    return Controls(page, source, model, threshold, compact, export_slot)
