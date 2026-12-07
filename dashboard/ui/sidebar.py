# Tạo thanh điều khiển bên phải để chọn trang, dữ liệu, mô hình và ngưỡng.
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from dashboard.services.data_service import DEMO_SOURCE
from dashboard.services.model_service import Model

DASHBOARD_PAGE = "Dashboard"
FRAUD_OVERVIEW_PAGE = "Fraud Overview"
PAGES = {
    DASHBOARD_PAGE: ("space_dashboard", "nav_comparison"),
    FRAUD_OVERVIEW_PAGE: ("query_stats", "nav_0"),
    "Single Transaction Check": ("credit_score", "nav_1"),
    "Batch Fraud Scan": ("stacks", "nav_2"),
    "Model & Threshold Lab": ("science", "nav_3"),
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


def navigation() -> str:
    page = st.session_state.get("page")
    if page not in PAGES:
        page = DASHBOARD_PAGE
        _go(page)
    with st.sidebar:
        st.html(Path(__file__).with_name("sidebar_header.html"), unsafe_allow_javascript=True)
        _group("MAIN")
        for name, (symbol, key) in PAGES.items():
            st.button(
                name,
                icon=f":material/{symbol}:",
                width="stretch",
                key=key,
                type="primary" if name == page else "secondary",
                on_click=_go,
                args=(name,),
            )
    return page


def sidebar(page: str, sources: list[str], models: list[Model]) -> Controls:
    with st.sidebar:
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
