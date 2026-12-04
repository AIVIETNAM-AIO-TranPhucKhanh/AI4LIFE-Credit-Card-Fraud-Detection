import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.data_checks import (
    LABEL_COLUMN,
    TIME_COLUMN,
    read_canonical_table,
)

SPLIT_NAMES = ("train", "val", "test")


def summarize_split(frame: pd.DataFrame, name: str) -> dict[str, int | float]:
    if (
        frame.empty
        or not np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        raise ValueError(f"{name}: expected nonempty, finite shared columns")
    times = frame[TIME_COLUMN]
    if not times.is_monotonic_increasing:
        raise ValueError(f"{name}: transaction times must be sorted")
    if not frame[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{name}: labels must be 0 or 1")
    frauds = int(frame[LABEL_COLUMN].sum())
    return {
        "rows": len(frame),
        "frauds": frauds,
        "fraud_rate": frauds / len(frame),
        "first_time_seconds": float(times.iat[0]),
        "last_time_seconds": float(times.iat[-1]),
    }


def read_split_export(directory: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Validate the shared split export written by KAN-36 without redefining its splits."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest must contain a JSON object")
    frames = {
        name: read_canonical_table(directory / f"{name}.csv") for name in SPLIT_NAMES
    }
    summaries = {name: summarize_split(frame, name) for name, frame in frames.items()}
    for earlier, later in pairwise(SPLIT_NAMES):
        if (
            summaries[earlier]["last_time_seconds"]
            >= summaries[later]["first_time_seconds"]
        ):
            raise ValueError(f"time overlap between {earlier} and {later}")

    cutoffs = {name: summaries[name]["first_time_seconds"] for name in ("val", "test")}
    if (
        manifest.get("splits") != summaries
        or manifest.get("cutoffs_seconds") != cutoffs
    ):
        raise ValueError(
            "manifest split statistics or cutoff times do not match the CSV files"
        )
    return frames, {
        "dataset": manifest.get("dataset"),
        "splits": summaries,
        "cutoffs_seconds": cutoffs,
    }
