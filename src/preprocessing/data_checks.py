from pathlib import Path

import numpy as np
import pandas as pd

from config.ml_checks import LABELS, SOURCE_LABEL_COLUMNS, TEXT_LABEL_DATASETS

TIME_COLUMN = "time_seconds"
LABEL_COLUMN = "is_fraud"
SHARED_COLUMNS = (TIME_COLUMN, "amount", LABEL_COLUMN)
METADATA = {"transaction_id", TIME_COLUMN, "label_available_time", LABEL_COLUMN}
RAW_LABEL_COLUMNS = set(SOURCE_LABEL_COLUMNS.values())
NON_FEATURE_COLUMNS = (
    METADATA
    | RAW_LABEL_COLUMNS
    | {
        "split",
        "scenario",
        "scenario_id",
        "origin",
        "episode",
        "is_probe",
        "TX_FRAUD_SCENARIO",
    }
)


def normalize_labels(
    frame: pd.DataFrame, dataset: str, labels: dict[str, int] | None = None
) -> pd.Series:
    """Validate one labeled source column and return the common target."""
    codes = LABELS if labels is None else labels
    if codes["legitimate"] == codes["fraud"]:
        raise ValueError("legitimate and fraud must have distinct labels")

    column = SOURCE_LABEL_COLUMNS[dataset]
    if column not in frame or frame.empty:
        raise ValueError(f"{dataset}: missing {column} or no labeled rows")

    raw = frame[column].astype("string").str.strip().str.lower()
    mapping = {
        "0": codes["legitimate"],
        "0.0": codes["legitimate"],
        "1": codes["fraud"],
        "1.0": codes["fraud"],
    }
    if dataset in TEXT_LABEL_DATASETS:
        mapping.update({"no": codes["legitimate"], "yes": codes["fraud"]})
    target = raw.map(mapping)
    if target.isna().any():
        bad_count = int(target.isna().sum())
        raise ValueError(f"{dataset}.{column}: {bad_count} missing or invalid labels")

    return target.astype("int64").rename(LABEL_COLUMN)


def read_canonical_table(path: Path) -> pd.DataFrame:
    """Read the three shared columns from an approved CSV or Parquet snapshot."""
    columns = list(SHARED_COLUMNS)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=columns).loc[:, columns]
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=columns)
    raise ValueError(f"unsupported snapshot format: {path.name}")


def feature_matrix(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select the approved numeric columns in the agreed order."""
    if not features or len(features) != len(set(features)):
        raise ValueError("configure a nonempty, unique shared feature list")
    if set(features) & NON_FEATURE_COLUMNS:
        raise ValueError("label or split metadata appears in the feature list")
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"missing shared features: {sorted(missing)}")
    numeric = frame.loc[:, features].apply(pd.to_numeric, errors="raise")
    if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("infinite shared feature value")
    return numeric


def validate_transactions(frame: pd.DataFrame, features: list[str]) -> None:
    """Validate the three-column contract before chronological evaluation."""
    missing = set(SHARED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing shared columns: {sorted(missing)}")
    if not frame[LABEL_COLUMN].isin(LABELS.values()).all():
        raise ValueError("nonstandard canonical label")
    for column in (TIME_COLUMN, "amount"):
        values = frame[column]
        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
            or not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()
        ):
            raise ValueError(f"{column} must contain finite numbers")
    feature_matrix(frame, features)


def chronological_split(
    frame: pd.DataFrame, windows: tuple[int, int, int], *, label_delay_seconds: int = 0
) -> dict[str, pd.DataFrame]:
    """Use fixed windows and apply the approved label-delay assumption at each cutoff."""
    first, second, as_of = windows
    if not first < second < as_of:
        raise ValueError("cutoffs must be in chronological order")
    if type(label_delay_seconds) is not int or label_delay_seconds < 0:
        raise ValueError("label delay must be a nonnegative number of whole seconds")

    time = frame[TIME_COLUMN]
    split_masks = {
        "train": (time.lt(first), first),
        "validation": (time.ge(first) & time.lt(second), second),
        "holdout": (time.ge(second) & time.lt(as_of), as_of),
    }

    splits = {}
    for name, (mask, cutoff) in split_masks.items():
        part = frame.loc[mask].sort_values(TIME_COLUMN, kind="stable").copy()
        if part.empty:
            raise ValueError(f"{name}: empty time window")
        if part[TIME_COLUMN].ge(cutoff - label_delay_seconds).any():
            raise ValueError(
                f"{name}: labels may be immature under the approved delay; review the embargo"
            )
        splits[name] = part
    return splits
