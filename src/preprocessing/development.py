"""Build training and validation partitions without parsing any held-out labels."""

import csv
import hashlib
import os
from contextlib import contextmanager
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
from src.preprocessing.r1_protocol import SPARKOV_VALIDATION_MONTHS, ulb_cuts
from src.preprocessing.source_identity import DEVELOPMENT_SHA256
from src.preprocessing.sparkov import LABEL_COLUMN, TEST_FILE, TIMESTAMP_COLUMN


def _check_header(stream, dataset, label):
    header = next(csv.reader([stream.readline().decode("utf-8-sig")]), [])
    stream.seek(0)
    required = {*RAW_FIELDS[dataset], label}
    allowed = required | set(OPTIONAL_FIELDS[dataset])
    if (
        len(header) != len(set(header))
        or not required.issubset(header)
        or set(header) - allowed
    ):
        raise ValueError(f"Invalid {dataset} CSV header")
    return header


def ulb_overlap(train, valid):
    """Compare the exact fitted predictor vectors; Time and label are excluded."""
    left = pd.MultiIndex.from_frame(train[ULB_PREDICTORS].astype("float64")).unique()
    right = pd.MultiIndex.from_frame(valid[ULB_PREDICTORS].astype("float64"))
    return right.isin(left)


def _ulb(path):
    header = _check_header(path, "ulb", "Class")
    # Adapt KAN-4 load_recorded_development: inspect only the entire clock, then
    # select the preceding data records from the original, time-ordered CSV.
    times = _number(pd.read_csv(path, usecols=["Time"])["Time"])
    if not len(times) or np.any(times < 0) or np.any(times[1:] < times[:-1]):
        raise ValueError("ULB needs a nonempty source CSV in chronological order")
    a, b = ulb_cuts(times)
    path.seek(0)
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
    meta = {
        "protocol": "KAN-4 chronological 60/20/20 clock-group starts with declared validation overlap policy",
        "validation_start_time": float(times[a]),
        "holdout_start_time": float(times[b]),
        "validation_as_of": float(times[b]),
        "source_rows": len(times),
        "validation_before_quarantine": len(stream),
        "holdout_rows_by_clock_only": len(times) - b,
        "holdout": "labels not read; historical KAN-4 EDA and holdout evaluation previously performed",
    }
    return train, stream, "Class", meta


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
            "validation_as_of": dates.iloc[-1].isoformat(),
            "holdout": "only the verified official development source was parsed",
            "duplicates": "reject repeated trans_num across development; retain distinct simultaneous events",
        },
    )


@contextmanager
def verified_development_source(dataset, path):
    """Verify before parsing and keep the same descriptor throughout the read."""
    path = Path(path)
    if dataset not in DEVELOPMENT_SHA256:
        raise ValueError("Unsupported dataset")
    if dataset == "sparkov" and path.name.casefold() == TEST_FILE.casefold():
        raise ValueError("The official Sparkov test file is reserved for holdout")
    with path.open("rb") as handle:
        initial = os.fstat(handle.fileno())
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        source_id = DEVELOPMENT_SHA256[dataset].get(fingerprint)
        if source_id is None:
            raise ValueError(
                f"Unapproved {dataset} development source SHA-256: {fingerprint}"
            )
        handle.seek(0)
        yield (
            handle,
            {
                "source_id": source_id,
                "source_sha256": fingerprint,
                "source_bytes": initial.st_size,
                "source_file": path.name,
            },
        )
        final = os.fstat(handle.fileno())
        if (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
            final.st_size,
            final.st_mtime_ns,
            final.st_ctime_ns,
        ):
            raise ValueError("Source file changed during loading")


def load_development(dataset, path: Path, *, ulb_cohort="quarantine"):
    """Return verified development rows, labels and cohort provenance."""
    if ulb_cohort not in ("quarantine", "full"):
        raise ValueError("Invalid ULB validation cohort")
    with verified_development_source(dataset, path) as (handle, source):
        train, valid, label, manifest = {
            "ulb": _ulb,
            "sparkov": _sparkov,
            "ieee-cis": _ieee,
        }[dataset](handle)
    return finish_development(
        dataset, train, valid, label, manifest, source, ulb_cohort=ulb_cohort
    )


def finish_development(dataset, train, valid, label, manifest, source, *, ulb_cohort):
    """Apply the shared development-only cohort and label rules after loading."""
    if ulb_cohort not in ("quarantine", "full"):
        raise ValueError("Invalid ULB validation cohort")
    if dataset == "ulb":
        overlap = ulb_overlap(train, valid)
        labels = _number(valid[label])
        manifest.update(
            validation_cohort=ulb_cohort,
            matched_train_predictors=int(overlap.sum()),
            matched_train_predictors_fraud=int((labels[overlap] == 1).sum()),
            quarantined_rows=int(overlap.sum()) if ulb_cohort == "quarantine" else 0,
            duplicates="retain within-window repeats; compare exact train predictor matches as a sensitivity",
        )
        if ulb_cohort == "quarantine":
            valid = valid.loc[~overlap]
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
    manifest.update(
        **source,
        dataset=dataset,
        label_availability="retrospective final labels; confirmation timestamps unavailable",
        train_rows=len(train),
        validation_rows=len(valid),
        train_fraud=int(ys[0].sum()),
        validation_fraud=int(ys[1].sum()),
    )
    return train, valid, *ys, manifest
