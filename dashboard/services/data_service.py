# Tìm, nạp và kiểm tra cấu trúc các nguồn giao dịch dùng chung cho dashboard.
import csv
import json
import os
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import ieee_cis, sparkov, training_data
from src.preprocessing.catalog import DevelopmentCatalog
from src.preprocessing.team_catalog import TeamDevelopmentCatalog

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DEMO_SOURCE = "Synthetic demo"
DEVELOPMENT_SPLITS = {"train": "Train", "val": "Validation"}
LABELS = ("Class", sparkov.LABEL_COLUMN, ieee_cis.LABEL, "label", "target")
IDS = (ieee_cis.TRANSACTION_ID, training_data.SPARKOV_ID, "transaction_id", "id")
AMOUNTS = ("Amount", "amt", "TransactionAmt", *training_data.SHARED_FEATURES)
TIMES = ("Time", sparkov.TIMESTAMP_COLUMN, ieee_cis.TIME, training_data.TIME_COLUMN)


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
    pin: str
    protocol: str


def _configured_sources(split: str):
    """Read the operator's list of development sources and their out-of-band pins."""
    try:
        entries = json.loads(os.getenv("AI4LIFE_DEVELOPMENT_CATALOGS", "[]"))
    except json.JSONDecodeError as error:
        raise ValueError("AI4LIFE_DEVELOPMENT_CATALOGS must be a JSON list.") from error
    if not isinstance(entries, list):
        raise ValueError("AI4LIFE_DEVELOPMENT_CATALOGS must be a JSON list.")
    for entry in entries:
        try:
            yield DevelopmentSource(
                Path(entry["manifest"]).absolute(), entry["dataset"], split, entry["sha256"], entry["protocol"],
            )
        except (KeyError, TypeError, ValueError):
            continue


def _admitted(source):
    path, dataset, pin = source.path, source.dataset, source.pin
    if source.protocol == "custodian-pinned-development-csv-v1":
        return DevelopmentCatalog(path, pin, dataset)
    return TeamDevelopmentCatalog(path, pin, dataset, protocol=source.protocol)


def dataset_catalog(_data_dir: Path = DATA_DIR) -> dict[str, DevelopmentSource]:
    # Retain the caller's optional root argument. Discovery is exclusively operator-configured.
    catalog = {}
    for train in _configured_sources("train"):
        try:
            _admitted(train)
        except (OSError, KeyError, TypeError, ValueError):
            continue
        for split, label in DEVELOPMENT_SPLITS.items():
            source = replace(train, split=split)
            name = f"{source.dataset.upper()} · {label} ({source.protocol} · {source.pin[:12]})"
            catalog[name] = source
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
    id_types = dict.fromkeys((*IDS, sparkov.CARD_COLUMN, "zip"), "string")
    labels = {name.casefold() for name in LABELS}
    usecols = None if include_labels else lambda name: name.strip().casefold() not in labels
    # CSV của Core giữ nguyên chuỗi đầu vào. Chỉ chuyển các cột số khi kiểm tra hoặc tạo đặc trưng.
    dtypes = id_types if include_labels else "string"
    return validate(
        pd.read_csv(
            source,
            dtype=dtypes,
            low_memory=False,
            encoding="utf-8-sig",
            usecols=usecols,
            keep_default_na=include_labels,
        )
    )


def open_local(name: str, source: DevelopmentSource) -> Dataset:
    if source.split not in DEVELOPMENT_SPLITS:
        raise ValueError("Choose a train or validation split.")
    if source not in _configured_sources(source.split):
        raise ValueError("Choose a source from the operator-approved development catalog.")
    catalog = _admitted(source)
    if isinstance(catalog, DevelopmentCatalog):
        frame = catalog.read("validation" if source.split == "val" else source.split)
    else:
        frame = catalog.read(source.split)
    frame, fields = validate(frame)
    return Dataset(name, f"{source.pin}:{source.split}", frame, fields, source.split)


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
