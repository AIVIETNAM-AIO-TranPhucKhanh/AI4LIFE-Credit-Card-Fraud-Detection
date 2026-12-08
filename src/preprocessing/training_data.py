# Chuẩn hóa giao dịch, chia tập và xuất dữ liệu kèm manifest.
import json
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .dataset_downloads import CARDHISTORY_FILES, CARDHISTORY_REVISION
from .dataset_files import require_files, stage_files
from .dataset_manifest import (
    AMOUNT_COLUMN,
    ENTITY_ID,
    EVENT_TIME,
    LABEL_COLUMN,
    MANIFEST_FILE,
    SPLIT_NAMES,
    SPLIT_ROLES,
    SPLIT_VERSION,
    TIME_COLUMN,
    TRANSACTION_ID,
    read_manifest,
    sha256_file,
    verify_split_file,
)
from .ieee_cis import TRANSACTION_FILE, load_ieee_cis
from .sparkov import TEST_FILE, TIMESTAMP_COLUMN, TRAIN_FILE
from .ulb import ULB_FILE

SPARKOV_ID = "trans_num"
SPARKOV_VALIDATION_MONTHS = 3
ULB_VALIDATION_START = 18 * 3600
ULB_TEST_START = 24 * 3600
IEEE_FRACTIONS = (0.70, 0.85)
S6E11_SEED = 42
S6E11_RATIOS = (0.70, 0.15, 0.15)
EPOCH = pd.Timestamp("1970-01-01")
SHARED_FEATURES = (AMOUNT_COLUMN,)
SOURCE_FILES = {
    "sparkov": (TRAIN_FILE, TEST_FILE),
    "ulb": (ULB_FILE,),
    "ieee-cis": (TRANSACTION_FILE,),
    "s6e11": ("train.csv",),
    "cardhistory-fraud": tuple(name for name in CARDHISTORY_FILES if name.endswith(".parquet") and name.startswith("data/")),
}
DATASETS = tuple(SOURCE_FILES)

@dataclass(frozen=True)
class SourceColumns:
    url: str
    currency: str
    amount: str
    label: str
    clock: str | None
    identifier: str | None = None
    entity: str | None = None
    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    history_keys: tuple[str, ...] = ()

    @property
    def required(self) -> tuple[str, ...]:
        return tuple(name for name in (self.amount, self.label, self.clock, self.identifier, self.entity) if name)

    @property
    def optional(self) -> tuple[str, ...]:
        return (*self.numeric, *self.categorical, *self.history_keys)

COLUMNS = {
    "sparkov": SourceColumns(
        "https://www.kaggle.com/datasets/kartik2112/fraud-detection", "USD", "amt", "is_fraud",
        TIMESTAMP_COLUMN, SPARKOV_ID, "cc_num",
        numeric=("city_pop",), categorical=("category",), history_keys=("merchant",),
    ),
    "ulb": SourceColumns(
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud", "EUR", "Amount", "Class", "Time",
        numeric=tuple(f"V{i}" for i in range(1, 29)),
    ),
    "ieee-cis": SourceColumns(
        "https://www.kaggle.com/competitions/ieee-fraud-detection/data", "USD", "TransactionAmt",
        "isFraud", "TransactionDT", "TransactionID",
        numeric=(*(f"C{i}" for i in range(1, 15)), *(f"D{i}" for i in (1, 2, 3, 4, 10, 15))),
        categorical=(
            "ProductCD", *(f"card{i}" for i in range(1, 7)), "addr1", "addr2",
            "P_emaildomain", "R_emaildomain", *(f"M{i}" for i in range(1, 10)),
        ),
    ),
    "s6e11": SourceColumns(
        "https://www.kaggle.com/competitions/playground-series-s6e11/data", "USD", "amount_usd",
        "is_fraud", None, "id",
        numeric=(
            "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "account_balance_usd", "cvv_retry_count", "velocity_score",
            "time_of_day_hour", "day_of_week", "prior_disputes",
        ),
        categorical=(
            "merchant_category", "card_type", "auth_method", "channel", "device_type",
            "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
            "billing_shipping_mismatch",
        ),
    ),
    "cardhistory-fraud": SourceColumns(
        "https://huggingface.co/datasets/toloka/CardHistory-Fraud", "USD", "amount", "is_fraud",
        "timestamp", "row_id", "card", categorical=("use_chip", "mcc", "merchant_state"),
        history_keys=("merchant_id",),
    ),
}

def _selected_columns(names, spec: SourceColumns, schema: str) -> list[str] | None:
    missing = set(spec.required).difference(names)
    if missing:
        raise ValueError(f"Missing source columns: {', '.join(sorted(missing))}")
    if schema == "native":
        return None
    selected = spec.required if schema == "shared" else (*spec.required, *spec.optional)
    return [name for name in selected if name in names]

def _read_csv(path: Path, spec: SourceColumns, schema: str) -> pd.DataFrame:
    names = pd.read_csv(path, nrows=0).columns
    text_columns = (spec.identifier, spec.entity)
    if schema == "standard":
        # Giữ nguyên mã như "001" hoặc "NA" trước khi chuẩn hóa các ô rỗng.
        text_columns += (*spec.categorical, *spec.history_keys)
    return pd.read_csv(
        path,
        usecols=_selected_columns(names, spec, schema),
        dtype={name: "string" for name in text_columns if name in names},
        keep_default_na=schema == "native",
        na_values=[""],
        low_memory=False,
    )

def _string(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace("", pd.NA)

def _numeric(series: pd.Series, *, required: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    invalid = ~np.isfinite(values)
    if required and invalid.any():
        raise ValueError(f"Invalid {series.name}")
    return values.mask(invalid)

def _normalise(
    raw: pd.DataFrame, spec: SourceColumns, schema: str, *, origin_id: str = "",
) -> pd.DataFrame:
    normal = pd.DataFrame(index=raw.index)
    ids = _string(raw[spec.identifier]) if spec.identifier else pd.Series(
        f"ulb-{origin_id}-" + raw.index.astype(str), index=raw.index, dtype="string"
    )
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"Missing or duplicate {spec.identifier}")
    normal[TRANSACTION_ID] = ids
    if spec.entity:
        normal[ENTITY_ID] = _string(raw[spec.entity])
    if spec.clock in (TIMESTAMP_COLUMN, "timestamp"):
        dates = pd.to_datetime(
            raw[spec.clock], format="%Y-%m-%d %H:%M:%S" if spec.clock == TIMESTAMP_COLUMN else None,
            errors="coerce",
        )
        if dates.isna().any() or dates.dt.tz is not None:
            raise ValueError(f"Invalid source-local {spec.clock}")
        normal[EVENT_TIME] = dates
        normal[TIME_COLUMN] = (dates - EPOCH).dt.total_seconds()
    elif spec.clock:
        normal[TIME_COLUMN] = _numeric(raw[spec.clock], required=True)
    else:
        normal[TIME_COLUMN] = np.nan
    normal[AMOUNT_COLUMN] = _numeric(raw[spec.amount], required=True)
    labels = pd.to_numeric(raw[spec.label], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{spec.label} must be 0 or 1")
    normal[LABEL_COLUMN] = labels.astype("int8")

    if schema == "native":
        return pd.concat([raw.drop(columns=normal.columns.intersection(raw.columns)), normal], axis="columns")
    if schema == "standard":
        optional = {
            name: _numeric(raw[name]) if name in spec.numeric else _string(raw[name])
            for name in spec.optional if name in raw
        }
        return pd.concat([normal, pd.DataFrame(optional, index=raw.index)], axis="columns")
    return normal

def _time_order(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(TIME_COLUMN, kind="stable", ignore_index=True)

def _fraction_cuts(frame: pd.DataFrame, fractions: tuple[float, float]) -> tuple[int, ...]:
    times = frame[TIME_COLUMN].to_numpy()
    boundaries = np.flatnonzero(times[:-1] != times[1:]) + 1
    if len(boundaries) < len(fractions):
        raise ValueError(f"Need {len(fractions) + 1} distinct timestamps")
    cuts = []
    first_available = 0
    for index, fraction in enumerate(fractions):
        remaining = len(fractions) - index - 1
        candidates = boundaries[first_available:len(boundaries) - remaining]
        nearest = int(np.abs(candidates - len(frame) * fraction).argmin())
        cuts.append(int(candidates[nearest]))
        first_available += nearest + 1
    return tuple(cuts)

def _partition(frame: pd.DataFrame, cuts: tuple[int, ...]) -> dict[str, pd.DataFrame]:
    positions = (0, *cuts, len(frame))
    if any(start >= stop for start, stop in pairwise(positions)):
        raise ValueError("Every split needs at least one row")
    return {
        name: frame.iloc[start:stop].reset_index(drop=True)
        for name, (start, stop) in zip(SPLIT_NAMES, pairwise(positions), strict=True)
    }

def _chronological(frame: pd.DataFrame, cutoffs: dict[str, float]) -> dict[str, pd.DataFrame]:
    if cutoffs["val"] >= cutoffs["test"]:
        raise ValueError("Validation cutoff must precede test cutoff")
    ordered = _time_order(frame)
    times = ordered[TIME_COLUMN].to_numpy()
    cuts = tuple(int(np.searchsorted(times, cutoffs[name])) for name in ("val", "test"))
    return _partition(ordered, cuts)

def _csv_splits(dataset: str, directory: Path, schema: str, source_digest: str | None):
    spec = COLUMNS[dataset]
    method = {"method": "chronological"}
    if dataset == "sparkov":
        train, test = (_read_csv(directory / name, spec, schema) for name in SOURCE_FILES[dataset])
        if train.empty or test.empty:
            raise ValueError("Sparkov source files need transactions")
        frame = _normalise(pd.concat([train, test], ignore_index=True), spec, schema)
        dates = frame[EVENT_TIME]
        origin = dates.min()
        val = dates.iloc[:len(train)].max() - pd.DateOffset(months=SPARKOV_VALIDATION_MONTHS)
        test_start = dates.iloc[len(train):].min()
        frame[TIME_COLUMN] = (dates - origin).dt.total_seconds()
        cutoffs = {"val": (val - origin).total_seconds(), "test": (test_start - origin).total_seconds()}
        strategy = {**method, "cutoffs_local": {"val": val.isoformat(), "test": test_start.isoformat()}}
        return _chronological(frame, cutoffs), origin.isoformat(), cutoffs, strategy

    path = directory / SOURCE_FILES[dataset][0]
    raw = load_ieee_cis(directory.parents[1]) if dataset == "ieee-cis" and schema == "native" else _read_csv(path, spec, schema)
    origin_id = (source_digest or sha256_file(path))[:20] if dataset == "ulb" else ""
    frame = _normalise(raw, spec, schema, origin_id=origin_id)
    if dataset == "ulb":
        cutoffs = {"val": ULB_VALIDATION_START, "test": ULB_TEST_START}
        return _chronological(frame, cutoffs), 0, cutoffs, method
    if dataset == "ieee-cis":
        ordered = _time_order(frame)
        cuts = _fraction_cuts(ordered, IEEE_FRACTIONS)
        cutoffs = {
            name: float(ordered[TIME_COLUMN].iat[index])
            for name, index in zip(("val", "test"), cuts, strict=True)
        }
        strategy = {**method, "cumulative_row_fractions": list(IEEE_FRACTIONS)}
        return _partition(ordered, cuts), 0, cutoffs, strategy

    ordered = frame.sort_values(TRANSACTION_ID, kind="stable", ignore_index=True)
    train_ratio, val_ratio, test_ratio = S6E11_RATIOS
    development, test = train_test_split(
        ordered, test_size=test_ratio, stratify=ordered[LABEL_COLUMN], random_state=S6E11_SEED,
    )
    train, val = train_test_split(
        development, test_size=val_ratio / (train_ratio + val_ratio),
        stratify=development[LABEL_COLUMN], random_state=S6E11_SEED,
    )
    splits = {name: part.reset_index(drop=True) for name, part in zip(SPLIT_NAMES, (train, val, test), strict=True)}
    if any(part[LABEL_COLUMN].nunique() != 2 for part in splits.values()):
        raise ValueError("S6E11 needs both classes in each stratified split")
    return splits, None, None, {
        "method": "stratified", "seed": S6E11_SEED,
        "ratios": dict(zip(SPLIT_NAMES, S6E11_RATIOS, strict=True)),
    }

def _cardhistory_batches(directory: Path, schema: str):
    from pyarrow.parquet import ParquetFile

    spec = COLUMNS["cardhistory-fraud"]
    previous_id = -1
    for filename in SOURCE_FILES["cardhistory-fraud"]:
        with ParquetFile(directory / filename) as source:
            names = source.schema_arrow.names
            if "split" not in names:
                raise ValueError("Missing CardHistory split column")
            columns = _selected_columns(names, spec, schema)
            if columns is not None:
                columns.append("split")
            for batch in source.iter_batches(batch_size=100_000, columns=columns):
                raw = batch.to_pandas()
                if raw.empty:
                    continue
                identifiers = raw[spec.identifier].to_numpy()
                if (
                    not np.issubdtype(identifiers.dtype, np.integer)
                    or identifiers[0] <= previous_id
                    or (identifiers[1:] <= identifiers[:-1]).any()
                ):
                    raise ValueError("CardHistory requires increasing row_id across source shards")
                previous_id = identifiers[-1]
                source_split = raw["split"].map({"train": "train", "validation": "val", "test": "test"})
                if not source_split.isin(SPLIT_NAMES).all():
                    raise ValueError("Invalid CardHistory source split")
                frame = _normalise(raw, spec, schema)
                for name in SPLIT_NAMES:
                    part = frame.loc[source_split.eq(name)]
                    if not part.empty:
                        yield name, part

def load_training_splits(
    dataset: str, data_dir: Path, *, schema: str = "shared",
) -> dict[str, pd.DataFrame]:
    # Đọc các khung dữ liệu đã tách với các cột chung, các đặc trưng tiêu chuẩn.
    if dataset not in DATASETS or schema not in ("shared", "standard", "native"):
        raise ValueError(f"Unknown dataset or schema: {dataset}, {schema}")
    directory = data_dir / "raw" / dataset
    require_files(directory, SOURCE_FILES[dataset])
    if dataset != "cardhistory-fraud":
        splits, _, _, _ = _csv_splits(dataset, directory, schema, None)
        return splits
    chunks = {name: [] for name in SPLIT_NAMES}
    for name, frame in _cardhistory_batches(directory, schema):
        chunks[name].append(frame)
    if not all(chunks.values()):
        raise ValueError("Every CardHistory split needs at least one row")
    return {name: pd.concat(parts, ignore_index=True) for name, parts in chunks.items()}

def load_prepared_split(dataset: str, directory: Path, split: str) -> pd.DataFrame:
    # Đọc một phần dữ liệu đã chuẩn bị sẵn theo tên Manifest của nó để huấn luyện hoặc đánh giá ngoại tuyến.
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split: {split}")
    manifest = read_manifest(directory / MANIFEST_FILE, dataset=dataset)
    entry = manifest["splits"][split]
    path = directory / entry["file"]
    verify_split_file(path, entry["sha256"])
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        string_columns = (TRANSACTION_ID, ENTITY_ID, *manifest["features"]["categorical"], *COLUMNS[dataset].history_keys)
        frame = pd.read_csv(
            path, dtype=dict.fromkeys(string_columns, "string"),
            keep_default_na=False, na_values=[""],
        )
    if len(frame) != entry["rows"]:
        raise ValueError("Split row count differs from its manifest")
    return frame

def _source_metadata(dataset: str, data_dir: Path) -> list[dict]:
    directory = data_dir / "raw" / dataset
    require_files(directory, SOURCE_FILES[dataset])
    sources = []
    for filename in SOURCE_FILES[dataset]:
        path = directory / filename
        sources.append({
            "path": path.relative_to(data_dir).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return sources

def _update_summary(summary: dict, frame: pd.DataFrame) -> None:
    summary["rows"] += len(frame)
    summary["frauds"] += int(frame[LABEL_COLUMN].sum())
    times = frame[TIME_COLUMN]
    for key, bound, extremum in (
        ("first_time_seconds", times.min(), min), ("last_time_seconds", times.max(), max),
    ):
        if pd.notna(bound):
            current = summary[key]
            summary[key] = float(bound) if current is None else extremum(current, float(bound))

def _write_parts(staged: Path, parts, *, parquet: bool) -> tuple[dict, list[str]]:
    summaries = {
        name: {
            "role": SPLIT_ROLES[name],
            "file": f"{name}.{'parquet' if parquet else 'csv'}",
            "rows": 0, "frauds": 0, "first_time_seconds": None, "last_time_seconds": None,
        }
        for name in SPLIT_NAMES
    }
    columns = []
    with ExitStack() as stack:
        writers = {}
        for name, frame in parts:
            if columns and columns != frame.columns.tolist():
                raise ValueError("Source shards have inconsistent columns")
            columns = frame.columns.tolist()
            output = staged / summaries[name]["file"]
            if parquet:
                from pyarrow import Table
                from pyarrow.parquet import ParquetWriter

                table = Table.from_pandas(frame, preserve_index=False)
                if name not in writers:
                    writers[name] = stack.enter_context(ParquetWriter(output, table.schema))
                writers[name].write_table(table)
            else:
                frame.to_csv(output, index=False, lineterminator="\n")
            _update_summary(summaries[name], frame)
    for summary in summaries.values():
        if not summary["rows"]:
            raise ValueError("Every split needs at least one row")
        summary["fraud_rate"] = summary["frauds"] / summary["rows"]
        summary["sha256"] = sha256_file(staged / summary["file"])
    return summaries, columns

def write_training_splits(dataset: str, data_dir: Path) -> Path:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    root = data_dir.resolve()
    data = root / "raw" / dataset
    sources = _source_metadata(dataset, root)
    revision = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]
    destination = root / "processed" / "training" / dataset / f"v{SPLIT_VERSION}-{revision}"
    is_cardhistory = dataset == "cardhistory-fraud"
    extension = "parquet" if is_cardhistory else "csv"
    files = (MANIFEST_FILE, *(f"{name}.{extension}" for name in SPLIT_NAMES))
    if not destination.exists():
        if is_cardhistory:
            parts = _cardhistory_batches(data, "standard")
            origin, cutoffs = EPOCH.isoformat(), None
            strategy = {
                "method": "source", "column": "split", "validation_value": "validation",
                "ordering": "card_then_time",
            }
        else:
            splits, origin, cutoffs, strategy = _csv_splits(dataset, data, "standard", sources[0]["sha256"])
            parts = splits.items()
        with stage_files(destination, files) as staged:
            summary, columns = _write_parts(staged, parts, parquet=is_cardhistory)
            if is_cardhistory and max(summary[name]["last_time_seconds"] for name in ("train", "val")) >= summary["test"]["first_time_seconds"]:
                raise ValueError("CardHistory test overlaps development time")
            if _source_metadata(dataset, root) != sources:
                raise ValueError("Source changed. Rerun.")
            spec = COLUMNS[dataset]
            manifest = {
                "dataset": dataset,
                "split_version": SPLIT_VERSION,
                "source": {
                    "url": spec.url, "content_revision": revision,
                    "download_revision": CARDHISTORY_REVISION if is_cardhistory else None,
                    "files": sources,
                },
                "currency": spec.currency,
                "identifiers": {
                    "transaction_id_source": spec.identifier or "source SHA-256 prefix and zero-based row position",
                    "entity_id_source": spec.entity,
                },
                "time": {
                    "source_column": spec.clock, "origin": origin, "timezone": None,
                    "kind": "source_local" if EVENT_TIME in columns else "relative" if spec.clock else "unavailable",
                },
                "split_strategy": strategy,
                "cutoffs_seconds": cutoffs,
                "features": {
                    "numeric": [AMOUNT_COLUMN, *(name for name in spec.numeric if name in columns)],
                    "categorical": [name for name in spec.categorical if name in columns],
                    "shared": list(SHARED_FEATURES),
                },
                "missing": {
                    "required": "reject missing transaction ID, amount, label or source time",
                    "absent_optional_columns": sorted(set(spec.optional) - set(columns)),
                    "optional_values": "retain nulls",
                    "numeric_imputer": "train median; zero for a feature entirely missing in train",
                    "categorical_encoder": "train one-hot; empty values use a reserved missing category; unknowns ignored",
                },
                "splits": summary,
            }
            (staged / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            read_manifest(staged / MANIFEST_FILE, dataset=dataset)
    require_files(destination, files)
    read_manifest(destination / MANIFEST_FILE, dataset=dataset)
    return destination
