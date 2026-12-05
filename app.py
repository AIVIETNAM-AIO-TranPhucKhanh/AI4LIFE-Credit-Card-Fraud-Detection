# Khởi chạy dashboard Streamlit và điều phối dữ liệu, trang, báo cáo.
import json
from pathlib import Path

import streamlit as st

from dashboard.services.data_service import (
    DEMO_SOURCE,
    UPLOAD_SOURCE,
    dataset_catalog,
    demo_dataset,
    open_local,
    open_upload,
)
from dashboard.services.model_service import model_catalog
from dashboard.ui import pages
from dashboard.ui.components import empty_state, page_header
from dashboard.ui.sidebar import sidebar


def main() -> None:
    st.set_page_config(
        page_title="AI4LIFE · Card fraud detection",
        page_icon=":material/shield:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(Path(__file__).resolve().parent / "dashboard/ui/styles.css")
    sources = dataset_catalog()
    models = model_catalog()
    cfg = sidebar(list(sources), models)
    dataset = None
    try:
        if cfg.source == DEMO_SOURCE:
            dataset = demo_dataset()
        elif cfg.source == UPLOAD_SOURCE:
            if cfg.upload is not None:
                dataset = open_upload(cfg.upload.name, cfg.upload.getvalue())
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
                "Open Menu to choose a project sample, the synthetic demo or a transaction CSV.",
                "database",
            )
        elif cfg.page == "Dashboard":
            summary = pages.dashboard(dataset, cfg)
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
