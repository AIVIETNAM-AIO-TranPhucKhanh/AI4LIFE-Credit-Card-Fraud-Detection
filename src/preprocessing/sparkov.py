# Đọc dữ liệu Sparkov và lấy mẫu theo giao dịch hoặc theo thẻ.
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from .dataset_files import download_files, require_files, stage_files

SPARKOV_DATASET = "kartik2112/fraud-detection"
TRAIN_FILE = "fraudTrain.csv"
TEST_FILE = "fraudTest.csv"
SPLIT_FILES = (TRAIN_FILE, TEST_FILE)
TIMESTAMP_COLUMN = "trans_date_trans_time"
LABEL_COLUMN = "is_fraud"
CARD_COLUMN = "cc_num"

def download_sparkov(data_dir: Path) -> Path:
    raw_dir = data_dir.resolve() / "raw" / "sparkov"
    download_files(SPARKOV_DATASET, raw_dir, SPLIT_FILES)
    return raw_dir

@dataclass(frozen=True)
class SplitSummary:
    rows: int
    frauds: int
    first_time: datetime | None
    last_time: datetime | None

def load_sparkov(
    data_dir: Path, *, columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Đọc mọi giao dịch trong từng tập phân tách Sparkov gốc.
    raw_dir = data_dir / "raw" / "sparkov"
    require_files(raw_dir, SPLIT_FILES)
    options = {"usecols": columns, "dtype": {CARD_COLUMN: "string"}}
    return pd.read_csv(raw_dir / TRAIN_FILE, **options), pd.read_csv(raw_dir / TEST_FILE, **options)

def _write_sorted_sample(sample: pd.DataFrame, path: Path, header: list[str]) -> None:
    sample = sample.sort_values(TIMESTAMP_COLUMN, kind="stable")
    sample.to_csv(path, index=False, header=header, lineterminator="\n")

# Lấy mẫu ngẫu nhiên bằng Pandas, sắp theo thời gian giao dịch và lưu CSV.
def _write_sample(source: Path, destination: Path, count: int, random_state: int) -> None:
    with source.open(encoding="utf-8-sig", newline="") as original:
        header = next(csv.reader(original), [])
        original.seek(0)
        df_full = pd.read_csv(original, dtype=str, keep_default_na=False)

    if TIMESTAMP_COLUMN not in df_full.columns:
        raise ValueError(f"{source.name} is missing {TIMESTAMP_COLUMN}")
    if count > len(df_full):
        raise ValueError(f"{source.name}: need {count:,} rows, found {len(df_full):,}")

    sample = df_full.sample(n=count, random_state=random_state)
    _write_sorted_sample(sample, destination, header)

# Đọc theo khối và giữ mọi giao dịch thuộc tập thẻ đã chọn.
def _write_card_sample(source: Path, destination: Path, cards: set[str]) -> None:
    with source.open(encoding="utf-8-sig", newline="") as original:
        header = next(csv.reader(original), [])
        original.seek(0)
        with pd.read_csv(original, dtype=str, keep_default_na=False, chunksize=50_000) as reader:
            selected = [chunk.loc[chunk[CARD_COLUMN].isin(cards)] for chunk in reader]

    _write_sorted_sample(pd.concat(selected, ignore_index=True), destination, header)

# Kiểm tra số dòng, nhãn 0/1 và mốc thời gian của hai tập trước khi dùng.
def _summarize_sample(path: Path, expected_rows: int | None) -> SplitSummary:
    sample = pd.read_csv(path, usecols=[TIMESTAMP_COLUMN, LABEL_COLUMN], dtype=str, keep_default_na=False)
    if expected_rows is not None and len(sample) != expected_rows:
        raise ValueError(f"Row count mismatch in {path.name}")
    if not sample[LABEL_COLUMN].isin(["0", "1"]).all():
        raise ValueError(f"Invalid labels in {path.name}")
    if sample.empty:
        return SplitSummary(0, 0, None, None)

    times = pd.to_datetime(sample[TIMESTAMP_COLUMN])
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError(f"Invalid timestamps in {path.name}")
    return SplitSummary(
        len(sample),
        int(sample[LABEL_COLUMN].eq("1").sum()),
        times.iloc[0].to_pydatetime(),
        times.iloc[-1].to_pydatetime(),
    )

def _summarize_splits(
    directory: Path, train_rows: int | None = None, test_rows: int | None = None,
) -> tuple[SplitSummary, SplitSummary]:
    require_files(directory, SPLIT_FILES)
    train = _summarize_sample(directory / TRAIN_FILE, train_rows)
    test = _summarize_sample(directory / TEST_FILE, test_rows)
    if train.last_time is None:
        raise ValueError("Empty Sparkov train sample")
    if test.first_time is not None and train.last_time >= test.first_time:
        raise ValueError("Train/test time overlap")
    return train, test

# Tải tệp gốc và lưu mỗi mẫu train/test theo số dòng và seed.
def prepare_sparkov(
    data_dir: Path,
    train_rows: int,
    test_rows: int,
    seed: int,
) -> tuple[Path, Path, SplitSummary, SplitSummary]:
    if min(train_rows, test_rows) < 1:
        raise ValueError("Row counts must be positive")

    root = data_dir.resolve()
    sample_dir = root / "processed" / "sparkov_small" / f"train-{train_rows}_test-{test_rows}_seed-{seed}_pandas"
    raw_dir = download_sparkov(root)

    if not sample_dir.exists():
        random_state = seed % (2**32)
        with stage_files(sample_dir, SPLIT_FILES) as staged:
            _write_sample(raw_dir / TRAIN_FILE, staged / TRAIN_FILE, train_rows, random_state)
            _write_sample(raw_dir / TEST_FILE, staged / TEST_FILE, test_rows, random_state)
            _summarize_splits(staged, train_rows, test_rows)
    train, test = _summarize_splits(sample_dir, train_rows, test_rows)
    return raw_dir, sample_dir, train, test

# Chọn thẻ từ train rồi giữ lịch sử của các thẻ đó trong hai tập gốc.
def prepare_sparkov_cards(
    data_dir: Path, card_count: int, seed: int,
) -> tuple[Path, Path, SplitSummary, SplitSummary]:
    if card_count < 1:
        raise ValueError("Card count must be positive")

    root = data_dir.resolve()
    sample_dir = root / "processed" / "sparkov_small" / f"cards-{card_count}_seed-{seed}"
    raw_dir = download_sparkov(root)

    if not sample_dir.exists():
        train_path = raw_dir / TRAIN_FILE
        card_column = pd.read_csv(
            train_path, usecols=[CARD_COLUMN], dtype=str, keep_default_na=False,
        )[CARD_COLUMN]
        available = card_column[card_column.ne("")].drop_duplicates()
        if card_count > len(available):
            raise ValueError(f"Sparkov train: need {card_count:,} cards, found {len(available):,}")
        cards = set(available.sample(n=card_count, random_state=seed % (2**32)))

        with stage_files(sample_dir, SPLIT_FILES) as staged:
            for filename in SPLIT_FILES:
                _write_card_sample(raw_dir / filename, staged / filename, cards)
            _summarize_splits(staged)
    train, test = _summarize_splits(sample_dir)
    return raw_dir, sample_dir, train, test
