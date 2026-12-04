# Đọc dữ liệu ULB và tạo mẫu giao dịch được sắp theo thời gian.
from pathlib import Path

import pandas as pd

from .dataset_files import download_files, require_files, stage_files

ULB_DATASET = "mlg-ulb/creditcardfraud"
ULB_FILE = "creditcard.csv"

def download_ulb(data_dir: Path) -> Path:
    raw_dir = data_dir.resolve() / "raw" / "ulb"
    download_files(ULB_DATASET, raw_dir, (ULB_FILE,))
    return raw_dir

def load_ulb(data_dir: Path, *, columns: list[str] | None = None) -> pd.DataFrame:
    # Đọc mọi giao dịch trong tệp CSV ULB gốc.
    raw_dir = data_dir / "raw" / "ulb"
    require_files(raw_dir, (ULB_FILE,))
    return pd.read_csv(raw_dir / ULB_FILE, usecols=columns)

# Kiểm tra cỡ mẫu và đếm số giao dịch gian lận.
def _fraud_count(path: Path, sample_rows: int) -> int:
    sample = pd.read_csv(path, usecols=["Time", "Class"], dtype=str, keep_default_na=False)
    if len(sample) != sample_rows or not sample["Class"].isin(["0", "1"]).all():
        raise ValueError("Invalid ULB sample rows or labels")
    times = pd.to_numeric(sample["Time"])
    if times.hasnans or not times.is_monotonic_increasing:
        raise ValueError("Invalid ULB sample time order")
    return int(sample["Class"].eq("1").sum())

# Tải ULB, lấy mẫu ngẫu nhiên, rồi sắp theo số giây từ giao dịch đầu.
def prepare_ulb(data_dir: Path, sample_rows: int, seed: int) -> tuple[Path, Path, int]:
    if sample_rows < 1:
        raise ValueError("Row count must be positive")

    root = data_dir.resolve()
    sample_dir = root / "processed" / "ulb_small" / f"rows-{sample_rows}_seed-{seed}"
    raw_dir = download_ulb(root)

    if not sample_dir.exists():
        full = pd.read_csv(raw_dir / ULB_FILE, dtype=str, keep_default_na=False)
        if sample_rows > len(full):
            raise ValueError(f"ULB: need {sample_rows:,} rows, found {len(full):,}")
        sample = full.sample(n=sample_rows, random_state=seed % (2**32))
        sample = sample.sort_values("Time", key=pd.to_numeric, kind="stable")
        with stage_files(sample_dir, (ULB_FILE,)) as staged:
            sample.to_csv(staged / ULB_FILE, index=False, lineterminator="\n")
            _fraud_count(staged / ULB_FILE, sample_rows)

    require_files(sample_dir, (ULB_FILE,))
    sample_path = sample_dir / ULB_FILE
    return raw_dir, sample_path, _fraud_count(sample_path, sample_rows)
