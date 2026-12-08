# Hợp đồng manifest dùng chung giữa bước chuẩn bị dữ liệu và dashboard.
import json
import re
from hashlib import file_digest
from math import isfinite
from pathlib import Path

MANIFEST_FILE = "manifest.json"
SPLIT_VERSION = 3
SPLIT_ROLES = {"train": "development", "val": "development", "test": "final_test"}
SPLIT_NAMES = tuple(SPLIT_ROLES)
TRANSACTION_ID = "transaction_id"
ENTITY_ID = "entity_id"
EVENT_TIME = "event_time"
TIME_COLUMN = "time_seconds"
AMOUNT_COLUMN = "amount"
LABEL_COLUMN = "is_fraud"

def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def read_manifest(path: Path, *, dataset: str) -> dict:
    # Đọc manifest và xác minh.
    try:
        if path.is_symlink():
            raise ValueError
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata["split_version"] != SPLIT_VERSION or metadata["dataset"] != dataset:
            raise ValueError

        method = metadata["split_strategy"]["method"]
        cutoffs = metadata["cutoffs_seconds"]
        expected_method = {"s6e11": "stratified", "cardhistory-fraud": "source"}.get(dataset, "chronological")
        if method != expected_method:
            raise ValueError
        if method == "chronological":
            if (
                not isinstance(cutoffs, dict)
                or set(cutoffs) != {"val", "test"}
                or not all(map(isfinite, cutoffs.values()))
            ):
                raise ValueError
            if not cutoffs["val"] < cutoffs["test"]:
                raise ValueError
        elif method not in ("stratified", "source") or cutoffs is not None:
            raise ValueError

        digests = set()
        splits = metadata["splits"]
        if set(splits) != set(SPLIT_ROLES):
            raise ValueError
        for name, role in SPLIT_ROLES.items():
            split = splits[name]
            if split["role"] != role or split["file"] not in (f"{name}.csv", f"{name}.parquet"):
                raise ValueError
            rows, frauds = split["rows"], split["frauds"]
            if type(rows) is not int or type(frauds) is not int or not 0 <= frauds <= rows or rows == 0:
                raise ValueError
            digest = split["sha256"]
            if not re.fullmatch(r"[a-f0-9]{64}", digest) or digest in digests:
                raise ValueError
            digests.add(digest)
        if method == "source":
            test_start = splits["test"]["first_time_seconds"]
            if not isfinite(test_start) or any(
                not isfinite(splits[name]["last_time_seconds"])
                or splits[name]["last_time_seconds"] >= test_start
                for name in ("train", "val")
            ):
                raise ValueError
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid or unsupported split manifest.") from error
    return metadata

def verify_split_file(path: Path, digest: str) -> None:
    if path.is_symlink() or sha256_file(path) != digest:
        raise ValueError("Split file checksum differs from its manifest.")
