# Khởi chạy dashboard Streamlit và điều phối dữ liệu, trang, báo cáo.
import json
from pathlib import Path

import streamlit as st

from dashboard.services.data_service import (
    DEMO_SOURCE,
    dataset_catalog,
    demo_dataset,
    open_local,
)
from dashboard.services.model_service import AMOUNT, PATTERN, model_catalog
from dashboard.ui import comparison, pages
from dashboard.ui.components import empty_state, page_header
from dashboard.ui.sidebar import (
    DASHBOARD_PAGE,
    FRAUD_OVERVIEW_PAGE,
    navigation,
    sidebar,
)


def main() -> None:
    st.set_page_config(
        page_title="AI4LIFE · Card fraud detection",
        page_icon=":material/shield:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(Path(__file__).resolve().parent / "dashboard/ui/styles.css")
    page = navigation()
    if page == DASHBOARD_PAGE:
        comparison.render()
        return

    try:
        sources = dataset_catalog()
    except (TypeError, ValueError) as error:
        st.warning(str(error))
        sources = {}
    try:
        models = model_catalog()
    except (TypeError, ValueError) as error:
        st.warning(str(error))
        models = [PATTERN, AMOUNT]
    cfg = sidebar(page, list(sources), models)
    dataset = None
    try:
        if cfg.source == DEMO_SOURCE:
            dataset = demo_dataset()
        else:
            dataset = open_local(cfg.source, sources[cfg.source])
    except (OSError, ValueError) as error:
        st.error(f"Could not read the workspace dataset. {error}")

    summary = None
    try:
        if cfg.page == "Batch Fraud Scan":
            summary = pages.batch(dataset, cfg)
        elif dataset is None:
            page_header(cfg.page, None, cfg.model, cfg.threshold)
            empty_state(
                "Choose a workspace dataset",
                "Open Menu to choose a training split, a validation split or the synthetic demo.",
                "database",
            )
        elif cfg.page == FRAUD_OVERVIEW_PAGE:
            summary = pages.fraud_overview(dataset, cfg)
        elif cfg.page == "Single Transaction Check":
            summary = pages.single(dataset, cfg)
        else:
            summary = pages.laboratory(dataset, cfg, models)
    except (OSError, ValueError) as error:
        st.error(str(error))
    cfg.export_slot.download_button(
        "Export report",
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) if summary else "",
        file_name="fraud-report.json",
        mime="application/json",
        key="report",
        disabled=summary is None,
        help="Download the metrics, source, model and threshold for the current result.",
        icon=":material/file_download:",
        on_click="ignore",
        width="stretch",
    )


if __name__ == "__main__":
    main()
