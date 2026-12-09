# Chọn nguồn, danh sách tệp và thư mục lưu cho từng dataset.
from pathlib import Path

from .dataset_files import download_competition_files, require_files, stage_files
from .ieee_cis import download_ieee_cis
from .sparkov import download_sparkov
from .ulb import download_ulb

RAW_DATASETS = ("sparkov", "ulb", "ieee-cis", "s6e11", "cardhistory-fraud")
S6E11_COMPETITION = "playground-series-s6e11"
S6E11_FILES = ("train.csv", "test.csv", "sample_submission.csv")
CARDHISTORY_REPO = "toloka/CardHistory-Fraud"
CARDHISTORY_REVISION = "71136b34bbb14fc7b6e96de86f3a8dc9c6d9ef2a"
CARDHISTORY_FILES = (
    *(f"data/part-{part:02}.parquet" for part in range(13)),
    "episodes.parquet",
    "reissues.parquet",
    "LICENSE",
    "NOTICE",
    "FINGERPRINT.json",
)

def download_s6e11(data_dir: Path) -> Path:
    raw_dir = data_dir.resolve() / "raw" / "s6e11"
    download_competition_files(S6E11_COMPETITION, raw_dir, S6E11_FILES)
    return raw_dir

# Tải các tệp dữ liệu.
def download_cardhistory(data_dir: Path) -> Path:
    raw_dir = data_dir.resolve() / "raw" / "cardhistory-fraud"
    if raw_dir.exists():
        require_files(raw_dir, CARDHISTORY_FILES)
        return raw_dir

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ValueError(
            "Install Hugging Face Hub: python -m pip install -r requirements/data.txt"
        ) from None

    with stage_files(raw_dir, CARDHISTORY_FILES) as staged:
        snapshot = staged.parent / "snapshot"
        try:
            snapshot_download(
                repo_id=CARDHISTORY_REPO,
                repo_type="dataset",
                revision=CARDHISTORY_REVISION,
                local_dir=snapshot,
                allow_patterns=list(CARDHISTORY_FILES),
            )
        except Exception as error:
            raise ValueError("CardHistory-Fraud download failed. Check the connection.") from error
        require_files(snapshot, CARDHISTORY_FILES)
        for name in CARDHISTORY_FILES:
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).replace(path)
    return raw_dir

def download_raw_dataset(dataset: str, data_dir: Path) -> Path:
    if dataset == "sparkov":
        return download_sparkov(data_dir)
    if dataset == "ulb":
        return download_ulb(data_dir)
    if dataset == "ieee-cis":
        return download_ieee_cis(data_dir, include_test=True)
    if dataset == "s6e11":
        return download_s6e11(data_dir)
    if dataset == "cardhistory-fraud":
        return download_cardhistory(data_dir)
    raise ValueError(f"Unknown dataset: {dataset}")
