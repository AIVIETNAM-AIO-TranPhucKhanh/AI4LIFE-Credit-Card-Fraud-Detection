# Điều phối mô hình demo và chấm điểm bằng hợp đồng Core Engine.
import os
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.services.data_service import ROOT, Dataset, Fields


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    dataset: str | None = None
    version: str | None = None
    registry_path: Path | None = None
    threshold: float | None = None
    history: bool = False
    score_description: str = "Synthetic review priority"

    @property
    def demo(self) -> bool:
        return self.kind != "core"


PATTERN = Model("Pattern baseline · demo", "pattern")
AMOUNT = Model("Amount baseline · demo", "amount")


def registered_bundles(root: Path = ROOT, *, verify_artifacts: bool = False) -> tuple[Path | None, list[dict]]:
    if find_spec("src.pipeline.inference") is None:
        return None, []

    from src.models.registry import DEFAULT_REGISTRY, BundleError, ModelUnavailable

    frozen = os.getenv("AI4LIFE_FROZEN_RELEASE", "0")
    configured = os.getenv("AI4LIFE_REGISTRY")
    if configured is None and frozen == "0":
        configured = str(root / DEFAULT_REGISTRY)
    try:
        registry = _registry(configured, frozen)
        return registry.root, registry.list_models(verify_artifacts=verify_artifacts)
    except (BundleError, ModelUnavailable, OSError) as error:
        raise ValueError(f"Could not read the Core Engine registry. {error}") from error


def model_catalog(root: Path = ROOT) -> list[Model]:
    path, entries = registered_bundles(root)
    if not entries:
        return [PATTERN, AMOUNT]

    from src.features.native import SPARKOV_COLD_PROFILE, SPARKOV_HISTORY_PROFILE

    models = [PATTERN, AMOUNT]
    for entry in entries:
        dataset, version, profile = (entry["dataset"], entry["model_version"], entry["feature_profile"])
        if dataset == "sparkov" and profile not in (SPARKOV_COLD_PROFILE, SPARKOV_HISTORY_PROFILE):
            continue
        models.append(
            Model(
                f"{entry['model_name']} · {dataset} · {version}",
                "core",
                dataset=dataset,
                version=version,
                registry_path=path,
                threshold=entry["threshold"],
                history=profile == SPARKOV_HISTORY_PROFILE,
                score_description=entry["score_semantics"],
            )
        )
    return models


@st.cache_resource(show_spinner=False, max_entries=4)
def _registry(path: str | None, frozen: str):
    from src.models.registry import BundleError, open_registry

    if frozen not in ("0", "1"):
        raise BundleError("AI4LIFE_FROZEN_RELEASE must be 0 or 1")
    return open_registry(path, frozen=frozen == "1")


def _baseline(frame: pd.DataFrame, fields: Fields, kind: str) -> np.ndarray:
    amount = np.log1p(np.abs(frame[fields.amount].to_numpy(dtype=float)))
    if kind == "amount":
        signal = (amount - np.log1p(600)) * 1.5
    else:
        signal = 0.62 * amount - 4.45
        if fields.family == "ULB":
            for col, weight in (("V14", 0.72), ("V12", 0.44), ("V17", 0.25)):
                if col in frame:
                    values = pd.to_numeric(frame[col], errors="coerce").fillna(0).to_numpy(dtype=float)
                    signal += weight * np.clip(-values, -3, 12)
        elif fields.family == "Sparkov" and "trans_date_trans_time" in frame:
            clock = pd.to_datetime(frame["trans_date_trans_time"], errors="coerce", utc=True)
            signal += 0.85 * clock.dt.hour.isin([22, 23, 0, 1, 2, 3]).to_numpy()
    return 1 / (1 + np.exp(-np.clip(signal, -35, 35)))


def _core_session(model: Model, fields: Fields):
    from src.models.registry import ModelUnavailable
    from src.pipeline.inference import scoring_session

    if fields.family.casefold() != model.dataset:
        raise ValueError(f"{model.name} requires native {model.dataset} transaction fields.")
    try:
        session = scoring_session(
            _registry(str(model.registry_path), os.getenv("AI4LIFE_FROZEN_RELEASE", "0")),
            model.dataset, model.version, history=model.history,
        )
        if float(session.metadata["threshold"]).hex() != float(model.threshold).hex():
            raise ValueError("Reload the model selection because its decision policy changed.")
        return session
    except (OSError, ImportError, ModelUnavailable) as error:
        raise ValueError(f"Could not load the Core Engine bundle for {model.name}.") from error


def _native_fields(session, frame):
    from src.features.native import OPTIONAL_FIELDS

    required = session.metadata["raw_fields"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing Core Engine inputs: {', '.join(missing[:8])}.")
    optional = [column for column in OPTIONAL_FIELDS[session.dataset] if column in frame]
    return frame.loc[:, [*required, *optional]]


def _core_scores(session, frame: pd.DataFrame) -> np.ndarray:
    rows = session.score(_native_fields(session, frame))
    return np.asarray([row["risk_score"] for row in rows], dtype=float)


def score_rows(model: Model, frame: pd.DataFrame, fields: Fields, *, history=None):
    """Return the canonical Core decision records for a single or ordered batch."""
    session = _core_session(model, fields)
    target = _native_fields(session, frame)
    if history is not None:
        if not model.history or len(target) != 1:
            raise ValueError("Seed history only for one target with a Sparkov history model.")
        session.seed_sparkov(_native_fields(session, history), target)
    return session.score(target)


def score(model: Model, frame: pd.DataFrame, fields: Fields) -> np.ndarray:
    if model.demo:
        return _baseline(frame, fields, model.kind)
    return _core_scores(_core_session(model, fields), frame)


@st.cache_data(show_spinner=False, max_entries=12)
def cached_scores(
    model: Model,
    source_token: str,
    _frame: pd.DataFrame,
    fields: Fields,
    bundle_identity: tuple = (),
    _session=None,
) -> np.ndarray:
    if _session is not None:
        return _core_scores(_session, _frame)
    return _baseline(_frame, fields, model.kind)


def score_dataset(model: Model, dataset: Dataset) -> np.ndarray:
    if model.demo:
        return cached_scores(model, dataset.token, dataset.frame, dataset.fields)

    # Kiểm tra bundle qua registry trước khi dùng lại kết quả chấm điểm trong bộ nhớ đệm.
    session = _core_session(model, dataset.fields)
    identity = (
        session.metadata["artifact_sha256"], tuple(session.metadata["feature_names"]),
        float(session.metadata["threshold"]).hex(), session.metadata["score_semantics"],
    )
    return cached_scores(model, dataset.token, dataset.frame, dataset.fields, identity, session)
