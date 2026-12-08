"""Đọc các tập development tách rời qua catalog được Data Owner cấp pin."""

import hashlib
import hmac
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import ieee_native
from src.features.native import RAW_FIELDS, _number, _sparkov_dates, transaction_ids
from src.preprocessing.development import _check_header, finish_development

_SPLIT_FILES = {"train": ("train.csv",), "validation": ("validation.csv", "val.csv")}
_LABELS = {"ulb": "Class", "sparkov": "is_fraud", "ieee-cis": "isFraud"}
_CLOCKS = {
    "ulb": "Time",
    "sparkov": "trans_date_trans_time",
    "ieee-cis": "TransactionDT",
}
_DTYPES = {
    "ulb": {"transaction_id": "string"},
    "sparkov": dict.fromkeys(
        ("cc_num", "trans_num", "trans_date_trans_time", "category", "merchant"),
        "string",
    ),
    "ieee-cis": dict.fromkeys([ieee_native.KEY, *ieee_native.CATEGORICAL], "string"),
}


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _clock(dataset, values):
    if dataset == "sparkov":
        return _sparkov_dates(values).to_numpy(dtype="datetime64[s]")
    if dataset == "ieee-cis":
        return ieee_native.clocks(values)
    times = _number(values)
    if (times < 0).any():
        raise ValueError("ULB event clock must be nonnegative")
    return times


@contextmanager
def _regular_file(directory, name):
    """Mở tệp catalog trực tiếp và kiểm tra định danh trước khi đọc."""
    if os.name == "nt":
        path = directory / name
        if path.resolve(strict=True) != path:
            raise ValueError("Catalog entry must use its canonical path")
        before = path.lstat()
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("Catalog entry must be an ordinary, unaliased file")
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (
                opened.st_nlink != 1
                or not os.path.samestat(before, opened)
                or not os.path.samestat(path.lstat(), opened)
                or path.resolve(strict=True) != path
            ):
                raise ValueError("Catalog entry changed before reading")
            yield handle
        return
    flags = os.O_RDONLY | os.O_NOFOLLOW
    root_fd = os.open(directory, flags | os.O_DIRECTORY)
    try:
        fd = os.open(name, flags | os.O_NONBLOCK, dir_fd=root_fd)
    finally:
        os.close(root_fd)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Catalog entry must be an ordinary, unaliased file")
        yield handle


def _pinned_manifest(manifest_path, expected_sha256):
    if not _digest(expected_sha256):
        raise ValueError("Supply a trusted catalog SHA-256")
    manifest = Path(manifest_path).absolute()
    if manifest.parent.resolve(strict=True) != manifest.parent:
        raise ValueError("Use a canonical catalog directory")
    with _regular_file(manifest.parent, manifest.name) as handle:
        contents = handle.read()
    if not hmac.compare_digest(hashlib.sha256(contents).hexdigest(), expected_sha256):
        raise ValueError("Development catalog digest does not match the trusted pin")
    return manifest.parent, json.loads(contents)


class DevelopmentCatalog:
    """Chỉ đọc CSV train và validation được nêu trong manifest có pin độc lập."""

    def __init__(self, manifest_path, expected_sha256, dataset):
        if dataset not in RAW_FIELDS:
            raise ValueError("Supply a supported dataset")
        self.directory, document = _pinned_manifest(manifest_path, expected_sha256)
        self.sha256 = expected_sha256
        if (
            not isinstance(document, dict)
            or document.get("schema_version") != 1
            or document.get("scope") != "development"
            or document.get("dataset") != dataset
            or not _digest(document.get("source_sha256"))
        ):
            raise ValueError("Expected a development catalog for the selected dataset")
        files = document.get("splits")
        if not isinstance(files, dict) or files.keys() != _SPLIT_FILES.keys():
            raise ValueError("Only the train and validation splits are allowed")
        for split, item in files.items():
            if (
                not isinstance(item, dict)
                or item.get("file") not in _SPLIT_FILES[split]
                or not _digest(item.get("sha256"))
                or type(item.get("rows")) is not int
                or item["rows"] < 1
            ):
                raise ValueError("Invalid development split declaration")
        try:
            cutoffs = _clock(
                dataset,
                pd.Series([document["validation_start"], document["development_end"]]),
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("Invalid development clock boundaries") from None
        if cutoffs[0] >= cutoffs[1]:
            raise ValueError("Invalid development clock order")
        self.dataset = dataset
        self.document = document
        self._cutoffs = cutoffs

    def read(self, split):
        if split not in _SPLIT_FILES:
            raise ValueError("Requested split is outside the development catalog")
        dataset = self.dataset
        label, clock = _LABELS[dataset], _CLOCKS[dataset]
        item = self.document["splits"][split]
        with _regular_file(self.directory, item["file"]) as handle:
            initial = os.fstat(handle.fileno())
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if not hmac.compare_digest(digest, item["sha256"]):
                raise ValueError("Development split digest mismatch")
            handle.seek(0)
            _check_header(handle, dataset, label)
            times = _clock(dataset, pd.read_csv(handle, usecols=[clock])[clock])
            boundary, end = self._cutoffs
            if (
                len(times) != item["rows"]
                or (times[1:] < times[:-1]).any()
                or (times >= (boundary if split == "train" else end)).any()
                or (split == "validation" and (times < boundary).any())
            ):
                raise ValueError("Development split is outside its declared cohort")
            handle.seek(0)
            frame = pd.read_csv(
                handle, dtype=_DTYPES[dataset], keep_default_na=False, low_memory=False
            )
            final = os.fstat(handle.fileno())
        if (
            (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns)
            != (final.st_size, final.st_mtime_ns, final.st_ctime_ns)
            or len(frame) != len(times)
            or not np.array_equal(_clock(dataset, frame[clock]), times)
        ):
            raise ValueError("Development split changed during loading")
        return frame


def load_catalog_development(
    dataset, path, expected_sha256, *, ulb_cohort="quarantine"
):
    catalog = DevelopmentCatalog(path, expected_sha256, dataset)
    train, valid = catalog.read("train"), catalog.read("validation")
    label = _LABELS[dataset]
    if dataset == "ulb":
        provided = "transaction_id" in train and "transaction_id" in valid
        if ("transaction_id" in train or "transaction_id" in valid) and not provided:
            raise ValueError("Supply ULB IDs for both splits or neither")
        if not provided:
            train["transaction_id"] = [f"ulb-row-{i}" for i in range(len(train))]
            valid["transaction_id"] = [
                f"ulb-row-{i}" for i in range(len(train), len(train) + len(valid))
            ]
    ids = transaction_ids(dataset, train.drop(columns=label)) + transaction_ids(
        dataset, valid.drop(columns=label)
    )
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated transaction IDs in development catalog")
    manifest = {
        "protocol": "custodian-pinned-development-csv-v1",
        "validation_start_time": catalog.document["validation_start"],
        "development_end": catalog.document["development_end"],
        "catalog_sha256": catalog.sha256,
    }
    return finish_development(
        dataset,
        train,
        valid,
        label,
        manifest,
        {"source_sha256": catalog.document["source_sha256"]},
        ulb_cohort=ulb_cohort,
    )
