# Tìm, nạp và kiểm tra cấu trúc các nguồn giao dịch dùng chung cho dashboard.
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import ieee_cis, sparkov, training_data, ulb

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DEMO_SOURCE = "Synthetic demo"
UPLOAD_SOURCE = "Upload a CSV…"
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


@dataclass
class Dataset:
    name: str
    token: str
    frame: pd.DataFrame
    fields: Fields


def dataset_catalog(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    # Ưu tiên mẫu có sẵn trong repo, sau đó liệt kê các mẫu và tập chia được tạo cục bộ.
    catalog = {}
    families = (
        ("ULB", "ulb", ulb.ULB_FILE, "ulb_small", "sample"),
        ("Sparkov", "sparkov", sparkov.TEST_FILE, "sparkov_small", "test sample"),
        ("Sparkov", "sparkov", sparkov.TRAIN_FILE, "sparkov_small", "train sample"),
        ("IEEE-CIS", "ieee-cis", ieee_cis.SAMPLE_FILE, "ieee_cis_small", "sample"),
    )
    for title, family, filename, prepared, purpose in families:
        sample = data_dir / "samples" / family / filename
        name = f"{title} · {purpose}"
        if sample.is_file():
            catalog[name] = sample
        for path in sorted((data_dir / "processed" / prepared).glob(f"*/{filename}")):
            variant = path.parent.name
            if variant in {"rows-25000_seed-42", "train-25000_test-10000_seed-42_pandas"}:
                catalog.setdefault(name, path)
            else:
                catalog[f"{name} · {variant}"] = path
    samples = data_dir / "samples"
    listed = set(catalog.values())
    for path in sorted(samples.rglob("*")):
        if path.suffix.lower() in {".csv", ".parquet"} and path.is_file() and path not in listed:
            catalog[f"Sample · {path.relative_to(samples).as_posix()}"] = path
    for family in training_data.DATASETS:
        base = data_dir / "processed" / "training" / family
        manifests = sorted(base.glob(f"*/{training_data.MANIFEST_FILE}"))
        for manifest in manifests:
            for split in training_data.SPLIT_NAMES:
                path = manifest.parent / f"{split}.csv"
                if path.is_file():
                    name = f"{family.upper()} · {split} (shared)"
                    if len(manifests) > 1:
                        name += f" · {manifest.parent.name}"
                    catalog[name] = path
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


def _read(source) -> tuple[pd.DataFrame, Fields]:
    # Đọc mã định danh dưới dạng chuỗi để giữ nguyên mã dài và các số 0 ở đầu.
    id_types = dict.fromkeys((*IDS, sparkov.CARD_COLUMN, "zip"), "string")
    if isinstance(source, Path) and source.suffix.lower() == ".parquet":
        return validate(pd.read_parquet(source))
    return validate(pd.read_csv(source, dtype=id_types, low_memory=False, encoding="utf-8-sig"))


@st.cache_data(show_spinner=False, max_entries=4)
def read_local(path: Path, revision: tuple[int, int]) -> tuple[pd.DataFrame, Fields]:
    return _read(path)


def open_local(name: str, path: Path) -> Dataset:
    stat = path.stat()
    rev = (stat.st_mtime_ns, stat.st_size)
    frame, fields = read_local(path, rev)
    return Dataset(name, f"{path}:{rev}", frame, fields)


@st.cache_data(show_spinner=False, max_entries=4)
def read_upload(token: str, _content: bytes) -> tuple[pd.DataFrame, Fields]:
    return _read(BytesIO(_content))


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
    return Dataset(DEMO_SOURCE, "synthetic-ulb-v1", frame, fields)


def transaction_ids(dataset: Dataset, index: pd.Index | None = None) -> pd.Series:
    index = dataset.frame.index if index is None else index
    generated = pd.Series("TX-" + (index + 1).astype(str).str.zfill(6), index=index)
    if dataset.fields.identifier:
        provided = dataset.frame.loc[index, dataset.fields.identifier].astype("string")
        return provided.where(provided.notna() & provided.ne(""), generated)
    return generated
