# Tìm, nạp và kiểm tra cấu trúc các nguồn giao dịch dùng chung cho dashboard.
import csv
import os
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import ieee_cis, sparkov, training_data
from src.preprocessing.dataset_manifest import (
    EVENT_TIME,
    MANIFEST_FILE,
    TIME_COLUMN,
    read_manifest,
    verify_split_file,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("AI4LIFE_DATA_DIR", str(ROOT / "data")))
DEMO_SOURCE = "Synthetic demo"
DEVELOPMENT_SPLITS = {"train": "Train", "val": "Validation"}
LABELS = ("Class", sparkov.LABEL_COLUMN, ieee_cis.LABEL, "label", "target")
IDS = ("transaction_id", ieee_cis.TRANSACTION_ID, training_data.SPARKOV_ID, "id")
AMOUNTS = ("Amount", "amt", "TransactionAmt", *training_data.SHARED_FEATURES, "amount_usd")
TIMES = (EVENT_TIME, TIME_COLUMN, "Time", sparkov.TIMESTAMP_COLUMN, ieee_cis.TIME)
PARQUET_PREVIEW_ROWS = 50_000


@dataclass(frozen=True)
class Fields:
    amount: str
    time: str | None
    label: str | None
    identifier: str | None
    family: str


@dataclass(frozen=True)
class Dataset:
    name: str
    token: str
    frame: pd.DataFrame
    fields: Fields
    split: str | None = None

    @property
    def allows_evaluation(self) -> bool:
        return self.split in DEVELOPMENT_SPLITS or self.split == "synthetic"


@dataclass(frozen=True)
class DevelopmentSource:
    path: Path
    dataset: str
    split: str


def dataset_catalog(data_dir: Path = DATA_DIR) -> dict[str, DevelopmentSource]:
    # Chỉ đưa train và validation từ manifest hiện hành vào dashboard.
    data_dir = data_dir.resolve()
    catalog = {}
    for family in training_data.DATASETS:
        base = data_dir / "processed" / "training" / family
        manifests = []
        for path in sorted(base.glob(f"*/{MANIFEST_FILE}")):
            try:
                if path.resolve() == path:
                    manifests.append((path, read_manifest(path, dataset=family)))
            except ValueError:
                continue
        for manifest, metadata in manifests:
            for split, role in DEVELOPMENT_SPLITS.items():
                path = manifest.parent / metadata["splits"][split]["file"]
                if path.is_file() and path.resolve() == path:
                    name = f"{family.upper()} · {role}"
                    if len(manifests) > 1:
                        name += f" · {manifest.parent.name}"
                    catalog[name] = DevelopmentSource(path, family, split)
    return catalog


def inspect_fields(frame: pd.DataFrame) -> Fields:
    if frame.empty:
        raise ValueError("The file has no transaction rows.")
    amount = next((col for col in AMOUNTS if col in frame), None)
    if amount is None:
        raise ValueError("An amount column is required: Amount, amt, TransactionAmt or amount.")
    time = next((col for col in TIMES if col in frame), None)
    label = next((col for col in LABELS if col in frame), None)
    identifier = next((col for col in IDS if col in frame), None)
    family = {"Amount": "ULB", "amt": "Sparkov", "TransactionAmt": "IEEE-CIS"}.get(amount, "Shared")
    return Fields(amount, time, label, identifier, family)


def validate(frame: pd.DataFrame) -> tuple[pd.DataFrame, Fields]:
    frame.columns = frame.columns.astype(str).str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    frame = frame.loc[:, ~frame.columns.str.match(r"^Unnamed: \d+$")].copy(deep=False)
    frame.index = pd.RangeIndex(len(frame))
    fields = inspect_fields(frame)
    amounts = pd.to_numeric(frame[fields.amount], errors="coerce")
    bad = ~np.isfinite(amounts.to_numpy(dtype=float, na_value=np.nan))
    if bad.any():
        raise ValueError(f"{int(bad.sum()):,} rows have a missing or non-numeric amount.")
    frame[fields.amount] = amounts
    if fields.label:
        source = frame[fields.label]
        labels = pd.to_numeric(source, errors="coerce")
        if (source.notna() & ~labels.isin([0, 1])).any():
            raise ValueError(f"{fields.label} must contain 0, 1 or an empty value.")
        frame[fields.label] = labels
    return frame, fields


def _read(source: Path | TextIOWrapper, *, include_labels: bool = True) -> tuple[pd.DataFrame, Fields]:
    # Đọc mã định danh dưới dạng chuỗi để giữ nguyên mã dài và các số 0 ở đầu.
    id_types = dict.fromkeys((*IDS, "entity_id", "merchant_id", sparkov.CARD_COLUMN, "zip"), "string")
    labels = {name.casefold() for name in LABELS}
    usecols = None if include_labels else lambda name: name.strip().casefold() not in labels
    return validate(
        pd.read_csv(
            source,
            dtype=id_types,
            low_memory=False,
            encoding="utf-8-sig",
            usecols=usecols,
            keep_default_na=include_labels,
        )
    )


@st.cache_data(show_spinner=False, max_entries=4)
def read_local(path: Path, revision: tuple[int, int], digest: str, rows: int) -> tuple[pd.DataFrame, Fields]:
    verify_split_file(path, digest)
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as source:
            actual_rows = source.metadata.num_rows
            if actual_rows != rows:
                raise ValueError("Split row count differs from its manifest.")
            batch = next(source.iter_batches(batch_size=PARQUET_PREVIEW_ROWS))
            frame, fields = validate(batch.to_pandas())
    else:
        frame, fields = _read(path)
        actual_rows = len(frame)
    stat = path.stat()
    if actual_rows != rows or (stat.st_mtime_ns, stat.st_size) != revision:
        raise ValueError("Split file changed or its row count differs from the manifest.")
    return frame, fields


def open_local(name: str, source: DevelopmentSource) -> Dataset:
    if source.split not in DEVELOPMENT_SPLITS:
        raise ValueError("Choose a train or validation split.")
    path = source.path
    if path.resolve() != path:
        raise ValueError("Choose a local development split from the catalog.")
    manifest = read_manifest(path.with_name(MANIFEST_FILE), dataset=source.dataset)
    entry = manifest["splits"][source.split]
    if path.name != entry["file"]:
        raise ValueError("Choose a local development split from the catalog.")
    stat = path.stat()
    rev = (stat.st_mtime_ns, stat.st_size)
    frame, fields = read_local(path, rev, entry["sha256"], entry["rows"])
    ids = frame.get("transaction_id")
    if ids is None or ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("This split needs unique transaction IDs.")
    cutoffs = manifest["cutoffs_seconds"]
    if cutoffs is not None:
        validation, holdout = cutoffs["val"], cutoffs["test"]
        if TIME_COLUMN not in frame:
            raise ValueError("This split needs the time_seconds column.")
        times = pd.to_numeric(frame[TIME_COLUMN], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        upper = validation if source.split == "train" else holdout
        if not (np.isfinite(times) & (times < upper)).all() or (
            source.split == "val" and (times < validation).any()
        ):
            raise ValueError("This split contains rows outside its development time window.")
    family = {"sparkov": "Sparkov", "ulb": "ULB", "ieee-cis": "IEEE-CIS"}.get(source.dataset, source.dataset)
    clock = None if manifest["split_strategy"]["method"] == "stratified" else fields.time
    if len(frame) < entry["rows"]:
        name += f" · first {len(frame):,} rows"
    return Dataset(
        name, f"{path}:{entry['sha256']}:{source.split}",
        frame, replace(fields, family=family, time=clock), source.split,
    )


@st.cache_data(show_spinner=False, max_entries=4)
def read_upload(token: str, _content: bytes) -> tuple[pd.DataFrame, Fields]:
    # CSV tải lên chỉ phục vụ chấm điểm. Bỏ cột nhãn ngay khi đọc.
    with TextIOWrapper(BytesIO(_content), encoding="utf-8-sig", newline="") as source:
        try:
            header = [name.strip().casefold() for name in next(csv.reader(source, strict=True), [])]
        except (UnicodeError, csv.Error) as error:
            raise ValueError("The transaction CSV needs a valid UTF-8 header.") from error
        if not header or len(set(header)) != len(header):
            raise ValueError("The transaction CSV needs a header with distinct columns.")
        source.seek(0)
        return _read(source, include_labels=False)


def open_upload(name: str, content: bytes) -> Dataset:
    token = sha256(content).hexdigest()
    frame, fields = read_upload(token, content)
    return Dataset(name, token, frame, fields)


@st.cache_data(show_spinner=False)
def demo_dataset() -> Dataset:
    rng = np.random.default_rng(42)
    rows = 1600
    latent = rng.random(rows) < 0.028
    frame = pd.DataFrame(rng.normal(size=(rows, 28)), columns=[f"V{i}" for i in range(1, 29)])
    for col in ("V12", "V14", "V17"):
        frame.loc[latent, col] -= rng.normal(3.5, 1.5, latent.sum())
    frame.insert(0, "Time", np.sort(rng.integers(0, 172800, rows)))
    frame["Amount"] = rng.lognormal(3.6 + latent * 0.8, 1.25).round(2)
    frame["Class"] = latent.astype(int)
    frame, fields = validate(frame)
    return Dataset(DEMO_SOURCE, "synthetic-ulb-v1", frame, fields, "synthetic")


def transaction_ids(dataset: Dataset, index: pd.Index | None = None) -> pd.Series:
    index = dataset.frame.index if index is None else index
    generated = pd.Series("TX-" + (index + 1).astype(str).str.zfill(6), index=index)
    if dataset.fields.identifier:
        provided = dataset.frame.loc[index, dataset.fields.identifier].astype("string")
        return provided.where(provided.notna() & provided.ne(""), generated)
    return generated
