# Tải dataset ieee_cis và lấy mẫu ngẫu nhiên.
import subprocess
from pathlib import Path

import pandas as pd

from .dataset_files import extract_files, require_files, stage_files

COMPETITION = "ieee-fraud-detection"
ARCHIVE_FILE = f"{COMPETITION}.zip"
TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"
RAW_FILES = (TRANSACTION_FILE, IDENTITY_FILE)
SAMPLE_FILE = "train.csv"
TRANSACTION_ID = "TransactionID"
TIME = "TransactionDT"
LABEL = "isFraud"
REPO_ROOT = Path(__file__).resolve().parents[2]

def load_ieee_cis_transactions(
    data_dir: Path, *, columns: list[str] | None = None,
) -> pd.DataFrame:
    # Đọc bảng giao dịch IEEE-CIS có gắn nhãn gốc.
    raw_dir = data_dir / "raw" / "ieee-cis"
    require_files(raw_dir, (TRANSACTION_FILE,))
    return pd.read_csv(raw_dir / TRANSACTION_FILE, usecols=columns, low_memory=False)

def load_ieee_cis(data_dir: Path) -> pd.DataFrame:
    # Đọc tất cả các giao dịch có gắn nhãn.
    raw_dir = data_dir / "raw" / "ieee-cis"
    require_files(raw_dir, (IDENTITY_FILE,))
    transactions = load_ieee_cis_transactions(data_dir)
    identity = pd.read_csv(raw_dir / IDENTITY_FILE, low_memory=False)
    if transactions[TRANSACTION_ID].isna().any() or identity[TRANSACTION_ID].isna().any():
        raise ValueError("Missing TransactionID in IEEE-CIS raw tables")
    return transactions.merge(identity, how="left", on=TRANSACTION_ID, validate="one_to_one")

# Dùng Kaggle CLI để tải bộ dữ liệu.
def _download_archive(directory: Path) -> Path:
    try:
        subprocess.run(
            ["kaggle", "competitions", "download", COMPETITION, "-p", str(directory), "-q"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        raise ValueError("Install Kaggle CLI: python -m pip install kaggle") from None
    except subprocess.CalledProcessError:
        raise ValueError("IEEE-CIS download failed. Sign in and accept the Kaggle rules.") from None
    require_files(directory, (ARCHIVE_FILE,))
    return directory / ARCHIVE_FILE

# Dùng CSV đã giải nén hoặc ZIP ở thư mục data. Chỉ tải khi thiếu cả hai.
def _prepare_raw(raw_dir: Path, archive: Path) -> None:
    if raw_dir.exists():
        require_files(raw_dir, RAW_FILES)
        return

    with stage_files(raw_dir, RAW_FILES) as staged:
        if archive.is_file():
            extract_files(archive, staged, RAW_FILES)
        else:
            downloaded = _download_archive(staged.parent)
            extract_files(downloaded, staged, RAW_FILES)
            downloaded.replace(archive)

# Chọn dòng ngẫu nhiên rồi đọc theo khối để tránh nạp toàn bộ bảng rộng vào RAM.
def _write_sample(raw_dir: Path, destination: Path, sample_rows: int, seed: int) -> None:
    transactions_path = raw_dir / TRANSACTION_FILE
    read_options = {"dtype": str, "keep_default_na": False}
    ids = pd.read_csv(transactions_path, usecols=[TRANSACTION_ID], **read_options)
    if sample_rows > len(ids):
        raise ValueError(f"{TRANSACTION_FILE}: need {sample_rows:,} rows, found {len(ids):,}")
    selected = ids.sample(n=sample_rows, random_state=seed % (2**32)).index
    with pd.read_csv(transactions_path, chunksize=25_000, **read_options) as reader:
        chunks = [chunk.loc[chunk.index.intersection(selected)] for chunk in reader]
    transactions = pd.concat(chunks, ignore_index=True)
    transactions = transactions.sort_values(TIME, key=pd.to_numeric, kind="stable")

    # Nối trái để giữ giao dịch thiếu bản ghi định danh.
    identity = pd.read_csv(raw_dir / IDENTITY_FILE, **read_options)
    sample = transactions.merge(identity, how="left", on=TRANSACTION_ID, validate="one_to_one")
    sample.to_csv(destination, index=False, lineterminator="\n")

# Kiểm tra mẫu đã lưu và đếm giao dịch gian lận.
def _fraud_count(sample_path: Path, sample_rows: int) -> int:
    sample = pd.read_csv(
        sample_path, usecols=[TIME, LABEL], dtype=str, keep_default_na=False,
    )
    if len(sample) != sample_rows or not sample[LABEL].isin(["0", "1"]).all():
        raise ValueError("Invalid IEEE-CIS sample rows or labels")
    times = pd.to_numeric(sample[TIME])
    if times.hasnans or not times.is_monotonic_increasing:
        raise ValueError("Invalid IEEE-CIS sample time order")
    return int(sample[LABEL].eq("1").sum())

# Lưu dữ liệu gốc và mẫu trong các đường dẫn data được Git bỏ qua.
def prepare_ieee_cis(
    sample_rows: int, seed: int, *, data_dir: Path | None = None,
) -> tuple[Path, Path, int]:
    if sample_rows < 1:
        raise ValueError("Row counts must be positive")
    root = (data_dir if data_dir is not None else REPO_ROOT / "data").resolve()
    raw_dir = root / "raw" / "ieee-cis"
    archive = root / ARCHIVE_FILE
    sample_dir = root / "processed" / "ieee_cis_small" / f"rows-{sample_rows}_seed-{seed}"
    sample_path = sample_dir / SAMPLE_FILE

    _prepare_raw(raw_dir, archive)
    if not sample_dir.exists():
        with stage_files(sample_dir, (SAMPLE_FILE,)) as staged:
            staged_sample = staged / SAMPLE_FILE
            _write_sample(raw_dir, staged_sample, sample_rows, seed)
            _fraud_count(staged_sample, sample_rows)
    return raw_dir, sample_path, _fraud_count(sample_path, sample_rows)
