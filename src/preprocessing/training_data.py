# Kiểm tra dữ liệu đầu vào và chia train, validation, test theo thời gian.
import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset_files import require_files, stage_files
from .ieee_cis import LABEL as IEEE_LABEL
from .ieee_cis import TIME as IEEE_TIME
from .ieee_cis import (
    TRANSACTION_FILE,
    TRANSACTION_ID,
    load_ieee_cis,
    load_ieee_cis_transactions,
)
from .sparkov import LABEL_COLUMN as SPARKOV_LABEL
from .sparkov import SPLIT_FILES as SPARKOV_FILES
from .sparkov import TIMESTAMP_COLUMN as SPARKOV_TIME
from .sparkov import load_sparkov
from .ulb import ULB_FILE, load_ulb

SOURCE_FILES = {"sparkov": SPARKOV_FILES, "ulb": (ULB_FILE,), "ieee-cis": (TRANSACTION_FILE,)}
DATASETS = tuple(SOURCE_FILES)
SPLIT_NAMES = ("train", "val", "test")
SPLIT_FILES = tuple(f"{name}.csv" for name in SPLIT_NAMES)
MANIFEST_FILE = "manifest.json"
SPLIT_VERSION = 3
TIME_COLUMN = "time_seconds"
LABEL_COLUMN = "is_fraud"
SHARED_FEATURES = ("amount",)
COMMON_COLUMNS = (TIME_COLUMN, *SHARED_FEATURES, LABEL_COLUMN)
SPARKOV_ID = "trans_num"
SPARKOV_VALIDATION_MONTHS = 3
EPOCH = pd.Timestamp("1970-01-01")

def _check_ids(ids: pd.Series) -> None:
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Missing or duplicate {ids.name}")

def _ordered_frame(source: pd.DataFrame, columns: list[str], schema: str) -> pd.DataFrame:
    # Kiểm tra tính hợp lệ của các trường dùng chung và tạo khóa theo trình tự thời gian.
    common = source[columns].set_axis(COMMON_COLUMNS, axis="columns")
    if columns[0] == SPARKOV_TIME:
        dates = pd.to_datetime(common[TIME_COLUMN], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        common[TIME_COLUMN] = (dates - EPOCH).dt.total_seconds()

    for column in COMMON_COLUMNS:
        common[column] = pd.to_numeric(common[column], errors="coerce")
        if not np.isfinite(common[column].to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Invalid {column}")
    if not common[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{LABEL_COLUMN} must be 0 or 1")

    if schema == "native":
        frame = pd.concat([source, common[[TIME_COLUMN]]], axis="columns")
    else:
        common[LABEL_COLUMN] = common[LABEL_COLUMN].astype("int8")
        frame = common

    if not frame[TIME_COLUMN].is_monotonic_increasing:
        frame = frame.sort_values(TIME_COLUMN, kind="stable", ignore_index=True)
    return frame

def _fraction_cuts(frame: pd.DataFrame, fractions: tuple[float, float]) -> tuple[int, ...]:
    # Chọn các điểm chia gần nhất giữa các dấu thời gian riêng biệt.
    times = frame[TIME_COLUMN].to_numpy()
    boundaries = np.flatnonzero(times[:-1] != times[1:]) + 1
    if len(boundaries) < len(fractions):
        raise ValueError(f"Need {len(fractions) + 1} distinct timestamps")

    cuts = []
    first_available = 0
    for index, fraction in enumerate(fractions):
        remaining_cuts = len(fractions) - index - 1
        candidates = boundaries[first_available:len(boundaries) - remaining_cuts]
        nearest = int(np.abs(candidates - len(frame) * fraction).argmin())
        cuts.append(int(candidates[nearest]))
        first_available += nearest + 1
    return tuple(cuts)

def ulb_cuts(times):
    """Preserve the audited KAN-4 cuts and keep equal clocks in the later window."""
    n = len(times)
    if not n or times[0] < 0 or np.any(times[1:] < times[:-1]):
        raise ValueError("ULB requires nonnegative sorted timestamps")
    train, valid = (int(np.searchsorted(times, times[n * pct // 100])) for pct in (60, 80))
    if not 0 < train < valid < n:
        raise ValueError("ULB needs distinct, nonempty chronological windows")
    return train, valid


def _slice_splits(frame: pd.DataFrame, cuts: tuple[int, ...]) -> tuple[pd.DataFrame, ...]:
    positions = (0, *cuts, len(frame))
    splits = []
    for start, end in pairwise(positions):
        split = frame.iloc[start:end].copy(deep=False)
        split.index = pd.RangeIndex(len(split))
        splits.append(split)
    return tuple(splits)

def _sparkov_splits(data_dir: Path, schema: str) -> tuple[tuple[pd.DataFrame, ...], str]:
    columns = [SPARKOV_TIME, "amt", SPARKOV_LABEL]
    projected = [*columns, SPARKOV_ID] if schema == "shared" else None
    raw_train, raw_test = load_sparkov(data_dir, columns=projected)
    _check_ids(pd.concat([raw_train[SPARKOV_ID], raw_test[SPARKOV_ID]], ignore_index=True))

    train_pool = _ordered_frame(raw_train, columns, schema)
    test = _ordered_frame(raw_test, columns, schema)
    if train_pool.empty or test.empty or train_pool[TIME_COLUMN].iat[-1] >= test[TIME_COLUMN].iat[0]:
        raise ValueError("Sparkov split is empty or overlaps")

    last_train = pd.Timestamp(train_pool[TIME_COLUMN].iat[-1], unit="s")
    start_val = last_train - pd.DateOffset(months=SPARKOV_VALIDATION_MONTHS)
    cut = int(train_pool[TIME_COLUMN].searchsorted((start_val - EPOCH).total_seconds()))
    if cut == 0:
        raise ValueError("Sparkov train needs over three months")

    origin = train_pool[TIME_COLUMN].iat[0]
    train_pool[TIME_COLUMN] = train_pool[TIME_COLUMN] - origin
    test[TIME_COLUMN] = test[TIME_COLUMN] - origin
    train, val = _slice_splits(train_pool, (cut,))
    return (train, val, test), pd.Timestamp(origin, unit="s").isoformat()

def _training_splits(
    dataset: str, data_dir: Path, schema: str,
) -> tuple[dict[str, pd.DataFrame], str | float]:
    if schema not in ("shared", "native"):
        raise ValueError(f"Unknown schema: {schema}")
    if dataset == "sparkov":
        splits, timestamp_origin = _sparkov_splits(data_dir, schema)
        return dict(zip(SPLIT_NAMES, splits, strict=True)), timestamp_origin
    if dataset == "ulb":
        columns = ["Time", "Amount", "Class"]
        source = load_ulb(data_dir, columns=columns if schema == "shared" else None)
    elif dataset == "ieee-cis":
        columns = [IEEE_TIME, "TransactionAmt", IEEE_LABEL]
        if schema == "shared":
            source = load_ieee_cis_transactions(data_dir, columns=[*columns, TRANSACTION_ID])
        else:
            source = load_ieee_cis(data_dir)
        _check_ids(source[TRANSACTION_ID])
        fractions = (0.70, 0.85)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    frame = _ordered_frame(source, columns, schema)
    cuts = ulb_cuts(frame[TIME_COLUMN].to_numpy()) if dataset == "ulb" else _fraction_cuts(frame, fractions)
    origin = frame[TIME_COLUMN].iat[0]
    frame[TIME_COLUMN] = frame[TIME_COLUMN] - origin
    return dict(zip(SPLIT_NAMES, _slice_splits(frame, cuts), strict=True)), float(origin)

def load_training_splits(
    dataset: str, data_dir: Path, *, schema: str = "shared",
) -> dict[str, pd.DataFrame]:
    # Trả về dữ liệu theo trình tự thời gian. Chế độ gốc giữ nguyên các cột nguồn và nhãn.
    splits, _ = _training_splits(dataset, data_dir, schema)
    return splits

def _source_metadata(dataset: str, data_dir: Path) -> list[dict[str, str | int]]:
    directory = data_dir / "raw" / dataset
    files = SOURCE_FILES[dataset]
    require_files(directory, files)
    metadata = []
    for filename in files:
        path = directory / filename
        stat = path.stat()
        metadata.append({
            "path": path.relative_to(data_dir).as_posix(),
            "size_bytes": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
        })
    return metadata

def write_training_splits(dataset: str, data_dir: Path) -> Path:
    # Lưu lược đồ dùng chung và siêu dữ liệu phân tách theo đường dẫn chạy có thể tái lập.
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    root = data_dir.resolve()
    sources = _source_metadata(dataset, root)
    fingerprint = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]
    destination = root / "processed" / "training" / dataset / f"v{SPLIT_VERSION}-{fingerprint}"
    files = (*SPLIT_FILES, MANIFEST_FILE)
    if not destination.exists():
        splits, origin = _training_splits(dataset, root, "shared")
        summary = {}
        with stage_files(destination, files) as staged:
            for name, frame in splits.items():
                frame.to_csv(staged / f"{name}.csv", index=False, lineterminator="\n")
                frauds = int(frame[LABEL_COLUMN].sum())
                summary[name] = {
                    "rows": len(frame),
                    "frauds": frauds,
                    "fraud_rate": frauds / len(frame),
                    "first_time_seconds": float(frame[TIME_COLUMN].iat[0]),
                    "last_time_seconds": float(frame[TIME_COLUMN].iat[-1]),
                }
            if _source_metadata(dataset, root) != sources:
                raise ValueError("Source changed. Rerun.")
            manifest = {
                "dataset": dataset,
                "split_version": SPLIT_VERSION,
                "source_files": sources,
                "time_origin": origin,
                "cutoffs_seconds": {name: summary[name]["first_time_seconds"] for name in ("val", "test")},
                "splits": summary,
            }
            (staged / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    require_files(destination, files)
    return destination
