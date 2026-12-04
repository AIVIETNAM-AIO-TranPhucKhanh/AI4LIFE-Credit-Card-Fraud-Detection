"""Build training and validation partitions without parsing any held-out labels."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.native import (
    OPTIONAL_FIELDS,
    RAW_FIELDS,
    ULB_PREDICTORS,
    _number,
    _sparkov_dates,
)
from src.preprocessing.ieee_development import load as _ieee
from src.preprocessing.sparkov import LABEL_COLUMN, TEST_FILE, TIMESTAMP_COLUMN
from src.preprocessing.training_data import SPARKOV_VALIDATION_MONTHS


def _check_header(path, dataset, label):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    required = {*RAW_FIELDS[dataset], label}
    allowed = required | set(OPTIONAL_FIELDS[dataset])
    if (
        len(header) != len(set(header))
        or not required.issubset(header)
        or set(header) - allowed
    ):
        raise ValueError(f"Invalid {dataset} CSV header")
    return header


def _predictor_hash(frame):
    # KAN-4 src/fraud_data.py, predictor_hash and remove_seen. Time is metadata.
    values = frame[ULB_PREDICTORS].astype("float64")
    return pd.util.hash_pandas_object(values.mask(values.eq(0), 0.0), index=False)


def _ulb(path):
    header = _check_header(path, "ulb", "Class")
    # Adapt KAN-4 load_recorded_development: inspect only the entire clock, then
    # select the preceding data records from the original, time-ordered CSV.
    times = _number(pd.read_csv(path, usecols=["Time"])["Time"])
    if not len(times) or np.any(times < 0) or np.any(times[1:] < times[:-1]):
        raise ValueError("ULB needs a nonempty source CSV in chronological order")
    # Keep ties together, following the frozen KAN-4 cuts (floor → group start).
    cuts = [
        int(np.searchsorted(times, times[int(len(times) * q)])) for q in (0.60, 0.80)
    ]
    a, b = cuts
    if not 0 < a < b < len(times):
        raise ValueError("ULB needs distinct, nonempty chronological windows")
    data = pd.read_csv(
        path,
        nrows=b,
        dtype={"transaction_id": "string"} if "transaction_id" in header else None,
    )
    if not np.array_equal(_number(data["Time"]), times[:b]):
        raise ValueError("ULB source changed during loading")
    if "transaction_id" not in data:
        data["transaction_id"] = ["ulb-row-" + str(i) for i in range(b)]
    if data["transaction_id"].isna().any() or data["transaction_id"].duplicated().any():
        raise ValueError("Invalid ULB source transaction IDs")
    train, stream = data.iloc[:a], data.iloc[a:]
    valid = stream.loc[~_predictor_hash(stream).isin(_predictor_hash(train))]
    meta = {
        "protocol": "KAN-4 chronological 60/20/20 clock-group starts plus train-predictor quarantine",
        "validation_start_time": float(times[a]),
        "holdout_start_time": float(times[b]),
        "source_rows": len(times),
        "validation_before_quarantine": len(stream),
        "quarantined_rows": len(stream) - len(valid),
        "holdout_rows_by_clock_only": len(times) - b,
        "holdout": "labels not read; historical KAN-4 EDA and holdout evaluation previously performed",
        "duplicates": "retain within-window predictor repeats; exclude validation predictors previously in train",
    }
    return train, valid, "Class", meta


def _sparkov(path):
    _check_header(path, "sparkov", LABEL_COLUMN)
    columns = [*RAW_FIELDS["sparkov"], LABEL_COLUMN]
    data = pd.read_csv(
        path,
        usecols=columns,
        keep_default_na=False,
        dtype={
            key: "string"
            for key in ["cc_num", "trans_num", TIMESTAMP_COLUMN, "category", "merchant"]
        },
    )
    if data.empty:
        raise ValueError("Empty Sparkov development source")
    ids = data["trans_num"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Sparkov contains missing or duplicate transaction IDs")
    dates = _sparkov_dates(data[TIMESTAMP_COLUMN])
    if not dates.is_monotonic_increasing:
        order = np.argsort(dates.to_numpy(), kind="stable")
        data = data.iloc[order].reset_index(drop=True)
        dates = dates.iloc[order].reset_index(drop=True)
    # Equivalent to KAN-36 _sparkov_splits using only the official training pool.
    boundary = dates.iloc[-1] - pd.DateOffset(months=SPARKOV_VALIDATION_MONTHS)
    cut = int(dates.searchsorted(boundary, side="left"))
    if not 0 < cut < len(data):
        raise ValueError(
            "Sparkov requires over three calendar months of source training history"
        )
    return (
        data.iloc[:cut],
        data.iloc[cut:],
        LABEL_COLUMN,
        {
            "protocol": "KAN-36: last three calendar months of official training pool are validation",
            "source_rows": len(data),
            "validation_start_time": dates.iloc[cut].isoformat(),
            "validation_cutoff": boundary.isoformat(),
            "holdout": "official fraudTest.csv never loaded",
            "duplicates": "reject repeated trans_num across development; retain distinct simultaneous events",
        },
    )


def load_development(dataset, path: Path):
    """Return train/validation feature inputs, binary labels, and source/split provenance."""
    path = Path(path)
    if dataset not in RAW_FIELDS:
        raise ValueError("Unsupported dataset")
    if dataset == "sparkov" and path.name.casefold() == TEST_FILE.casefold():
        raise ValueError("The official Sparkov test file is reserved for holdout")
    initial = path.stat()
    with path.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    train, valid, label, manifest = {
        "ulb": _ulb,
        "sparkov": _sparkov,
        "ieee-cis": _ieee,
    }[dataset](path)
    if train.empty or valid.empty:
        raise ValueError("Empty development split after applying the cohort policy")
    train = train.reset_index(drop=True)
    valid = valid.reset_index(drop=True)
    ys = []
    for part in (train, valid):
        values = _number(part.pop(label))
        if not np.isin(values, [0.0, 1.0]).all():
            raise ValueError("Non-binary development labels")
        ys.append(values.astype("int8"))
    final = path.stat()
    if (initial.st_size, initial.st_mtime_ns, initial.st_ino) != (
        final.st_size,
        final.st_mtime_ns,
        final.st_ino,
    ):
        raise ValueError("Source file changed during loading")
    manifest.update(
        dataset=dataset,
        source_sha256=fingerprint,
        source_bytes=initial.st_size,
        source_file=path.name,
        train_rows=len(train),
        validation_rows=len(valid),
        train_fraud=int(ys[0].sum()),
        validation_fraud=int(ys[1].sum()),
    )
    return train, valid, *ys, manifest
