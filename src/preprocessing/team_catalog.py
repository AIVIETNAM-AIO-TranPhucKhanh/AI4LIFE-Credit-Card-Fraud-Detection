"""Open standard development projections from a custodian-pinned KAN-36 v3 manifest."""

import csv
import hashlib
import hmac
import json
import math
import os
import re

import numpy as np
import pandas as pd

from src.preprocessing.catalog import _digest, _pinned_manifest, _regular_file

TEAM_PROTOCOLS = {
    "ulb": "kan36-v3-ulb-day1-day2",
    "sparkov": "kan36-v3-sparkov-merged-chronological",
    "ieee-cis": "kan36-v3-ieee-chronological-70-15-15",
    "s6e11": "kan36-v3-s6e11-stratified-42",
    "cardhistory-fraud": "kan36-v3-cardhistory-source",
}
_METHODS = {"s6e11": "stratified", "cardhistory-fraud": "source"}
_ROLES = {"train": "development", "val": "development", "test": "final_test"}
_REQUIRED = {"transaction_id", "time_seconds", "amount", "is_fraud"}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _clock_contract(dataset, doc):
    strategy, cutoffs = doc["split_strategy"], doc["cutoffs_seconds"]
    method = _METHODS.get(dataset, "chronological")
    if strategy["method"] != method:
        raise ValueError("Split method is incompatible with the team protocol")
    if method == "chronological":
        if (
            set(cutoffs) != {"val", "test"}
            or not all(_finite(c) for c in cutoffs.values())
            or not 0 <= cutoffs["val"] < cutoffs["test"]
        ):
            raise ValueError("Invalid chronological cutoff pair")
        if dataset == "ulb" and cutoffs != {"val": 64800, "test": 86400}:
            raise ValueError("ULB cutoff pair is incompatible with KAN-36 v3")
        if dataset == "ieee-cis" and strategy["cumulative_row_fractions"] != [
            0.70,
            0.85,
        ]:
            raise ValueError("IEEE-CIS fractions are incompatible with KAN-36 v3")
        if dataset == "sparkov":
            origin = pd.Timestamp(doc["time"]["origin"])
            local = strategy["cutoffs_local"]
            for key in ("val", "test"):
                date = pd.Timestamp(local[key])
                if origin.tz is not None or date.tz is not None:
                    raise ValueError("Sparkov requires its source-local clock")
                if (date - origin).total_seconds() != cutoffs[key]:
                    raise ValueError("Sparkov relative and local cutoffs disagree")
    elif cutoffs is not None:
        raise ValueError("This team protocol has no chronological cutoff pair")
    if method == "stratified" and (
        strategy["seed"] != 42
        or strategy["ratios"] != {"train": 0.70, "val": 0.15, "test": 0.15}
        or doc["time"]["kind"] != "unavailable"
    ):
        raise ValueError(
            "S6E11 requires the declared stratified protocol without a clock"
        )
    if method == "source" and (
        strategy["column"],
        strategy["validation_value"],
        strategy["ordering"],
    ) != ("split", "validation", "card_then_time"):
        raise ValueError("Unexpected CardHistory source split protocol")
    return method, cutoffs


def _check_splits(dataset, splits, method, cutoffs):
    extension = "parquet" if dataset == "cardhistory-fraud" else "csv"
    if set(splits) != set(_ROLES):
        raise ValueError("Unexpected manifest split names")
    digests = set()
    for split, role in _ROLES.items():
        item = splits[split]
        rows, frauds = item["rows"], item["frauds"]
        digest = item["sha256"]
        if (
            item["role"] != role
            or item["file"] != f"{split}.{extension}"
            or type(rows) is not int
            or type(frauds) is not int
            or not 0 <= frauds <= rows
            or rows <= 0
            or not _digest(digest)
            or digest in digests
        ):
            raise ValueError("Invalid manifest split identity")
        digests.add(digest)
        low, high = item["first_time_seconds"], item["last_time_seconds"]
        if method == "stratified":
            if low is not None or high is not None:
                raise ValueError("S6E11 has no full event clock")
        elif not _finite(low) or not _finite(high) or low > high:
            raise ValueError("Invalid split clock bounds")
    if method == "chronological" and not (
        splits["train"]["last_time_seconds"]
        < cutoffs["val"]
        <= splits["val"]["first_time_seconds"]
        <= splits["val"]["last_time_seconds"]
        < cutoffs["test"]
        <= splits["test"]["first_time_seconds"]
    ):
        raise ValueError("Split clock bounds cross the declared cutoffs")
    if method == "source" and (
        max(splits[split]["last_time_seconds"] for split in ("train", "val"))
        >= splits["test"]["first_time_seconds"]
    ):
        raise ValueError("Development clock bounds overlap the reserved source split")


def _csv_frame(handle):
    header = next(csv.reader([handle.readline().decode("utf-8-sig")]), [])
    if len(header) != len(set(header)) or not _REQUIRED.issubset(header):
        raise ValueError("Invalid team standard CSV header")
    handle.seek(0)
    # Preserve categoricals and IDs such as "001" or "NA" literally.
    return pd.read_csv(handle, dtype="string", keep_default_na=False)


def _stamp(info):
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


class TeamDevelopmentCatalog:
    """Read only pinned train/validation files, with a separate team cohort identity."""

    def __init__(self, manifest, expected_sha256, dataset, *, protocol):
        if protocol is None or TEAM_PROTOCOLS.get(dataset) != protocol:
            raise ValueError("Select the explicit KAN-36 v3 protocol for this dataset")
        self.directory, doc = _pinned_manifest(manifest, expected_sha256)
        try:
            if (
                doc["dataset"] != dataset
                or doc["split_version"] != 3
                or doc.get("protocol_id", protocol) != protocol
            ):
                raise ValueError(
                    "Team manifest identity is incompatible with KAN-36 v3"
                )
            items = doc["source"]["files"]
            if (
                not isinstance(items, list)
                or not items
                or not all(_digest(item["sha256"]) for item in items)
            ):
                raise ValueError("Invalid source fingerprints")
            revision = hashlib.sha256(
                json.dumps(items, sort_keys=True).encode()
            ).hexdigest()[:16]
            if doc["source"]["content_revision"] != revision:
                raise ValueError(
                    "Source revision does not match the manifest file identities"
                )
            method, cutoffs = _clock_contract(dataset, doc)
            splits = doc["splits"]
            _check_splits(dataset, splits, method, cutoffs)
            self.numeric, self.categorical = self._features(doc)
        except (AttributeError, KeyError, OverflowError, TypeError) as error:
            raise ValueError("Invalid KAN-36 v3 manifest") from error
        self.dataset = dataset
        self.protocol = protocol
        self.sha256 = expected_sha256
        self.source_revision = revision
        self.source_sha256 = tuple(item["sha256"] for item in items)
        self._splits = {split: splits[split] for split in ("train", "val")}
        self._method = method
        self.development_end = cutoffs["test"] if cutoffs is not None else None

    def _features(self, doc):
        specification = doc["features"]
        numeric, categorical = (
            specification[key] for key in ("numeric", "categorical")
        )
        if (
            not isinstance(numeric, list)
            or not isinstance(categorical, list)
            or not all(isinstance(c, str) and c for c in numeric + categorical)
            or len(set(numeric + categorical)) != len(numeric + categorical)
            or set(numeric + categorical)
            & {"transaction_id", "entity_id", "time_seconds", "event_time", "is_fraud"}
            or "amount" not in numeric
        ):
            raise ValueError("Invalid team feature declaration")
        return tuple(numeric), tuple(categorical)

    def read(self, split):
        if split not in self._splits:
            raise ValueError("Only pinned team development splits may be opened")
        item = self._splits[split]
        with _regular_file(self.directory, item["file"]) as handle:
            initial = _stamp(os.fstat(handle.fileno()))
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if not hmac.compare_digest(actual, item["sha256"]):
                raise ValueError("Team development file checksum mismatch")
            handle.seek(0)
            if item["file"].endswith(".csv"):
                frame = _csv_frame(handle)
            else:
                # The Parquet reader uses the same descriptor after admission.
                frame = pd.read_parquet(handle)
            if initial != _stamp(os.fstat(handle.fileno())):
                raise ValueError("Team development file changed while reading")
        self._validate(frame, item)
        return frame

    def _validate(self, frame, item):
        if (
            not (_REQUIRED | set(self.numeric) | set(self.categorical)).issubset(
                frame.columns
            )
            or len(frame) != item["rows"]
        ):
            raise ValueError("Team development rows differ from the manifest")
        ids = frame["transaction_id"].astype("string")
        if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
            raise ValueError(
                "Team development transaction IDs must be stable and unique"
            )
        if self.dataset == "ulb":
            prefix = re.escape(self.source_sha256[0][:20])
            if not ids.str.fullmatch(rf"ulb-{prefix}-[0-9]+").all():
                raise ValueError("ULB transaction IDs do not match the source revision")
        label = pd.to_numeric(frame["is_fraud"], errors="coerce")
        amounts = pd.to_numeric(frame["amount"], errors="coerce")
        if (
            not label.isin([0, 1]).all()
            or int(label.sum()) != item["frauds"]
            or not np.isfinite(amounts.to_numpy(dtype=float, na_value=np.nan)).all()
        ):
            raise ValueError("Team development labels or amounts are invalid")
        clocks = pd.to_numeric(frame["time_seconds"], errors="coerce")
        if self._method == "stratified":
            if not (frame["time_seconds"].isna() | frame["time_seconds"].eq("")).all():
                raise ValueError("S6E11 must not synthesize an event clock")
        elif (
            not np.isfinite(clocks.to_numpy(dtype=float, na_value=np.nan)).all()
            or clocks.min() != item["first_time_seconds"]
            or clocks.max() != item["last_time_seconds"]
            or (self._method == "chronological" and not clocks.is_monotonic_increasing)
        ):
            raise ValueError("Team development records violate the pinned clock bounds")
        frame["transaction_id"] = ids
        frame["time_seconds"] = clocks
        frame["amount"] = amounts
        frame["is_fraud"] = label.astype("int8")

    def read_pair(self):
        train, validation = self.read("train"), self.read("val")
        if train["transaction_id"].isin(validation["transaction_id"]).any():
            raise ValueError("Team development splits share transaction IDs")
        return train, validation
