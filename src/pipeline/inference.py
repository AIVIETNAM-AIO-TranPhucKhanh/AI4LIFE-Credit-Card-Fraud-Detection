"""Score native transactions with trusted registry bundles and request-scoped history."""

import csv
import json
from itertools import islice

import numpy as np
import pandas as pd

from src.features.native import (
    RAW_FIELDS,
    SPARKOV_COLD_PROFILE,
    SPARKOV_HISTORY_PROFILE,
    FeatureSession,
    _sparkov_dates,
    _tokens,
    transaction_ids,
)
from src.models.registry import BundleError
from src.models.scoring import risk_scores


class InputError(ValueError):
    """An error that can be reported without including source field values."""


class ScoringSession:
    """One ordered input stream; create a new instance for each independent replay."""

    def __init__(self, dataset, metadata, model):
        self.dataset = dataset
        self.metadata = metadata
        self.model = model
        self.features = FeatureSession(
            dataset, sparkov_history=metadata["feature_profile"] != SPARKOV_COLD_PROFILE
        )
        if metadata["dataset"] != dataset:
            raise BundleError("Dataset and model bundle disagree.")

    def seed_sparkov(self, history, target):
        """Seed the prior events of one target card in a request-owned session."""
        try:
            card = _tokens(target["cc_num"], allow_int=True).iat[0]
            if not _tokens(history["cc_num"], allow_int=True).eq(card).all():
                raise ValueError("Different card")
            before = _sparkov_dates(history["trans_date_trans_time"])
            if before.max() >= _sparkov_dates(target["trans_date_trans_time"]).iat[0]:
                raise ValueError("History is not strictly earlier")
            self.features.transform(history)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise InputError(
                "History must contain valid, distinct, ordered events of the target card strictly before the transaction."
            ) from exc

    def score(self, frame):
        if frame.empty:
            raise InputError("At least one transaction is required.")
        try:
            ids = transaction_ids(self.dataset, frame)
            features = self.features.transform(frame)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            # Pandas/estimator exceptions may echo card numbers or entire inputs.
            raise InputError(
                "Invalid transaction fields, values, repeated ID or event order. "
                "Check the selected dataset's input contract."
            ) from exc
        if list(features.columns) != self.metadata["feature_names"]:
            raise BundleError(
                "Model feature order does not match this feature profile."
            )
        try:
            scores = risk_scores(self.model, features)
        except (ValueError, TypeError, IndexError) as exc:
            raise BundleError(
                "The model could not score this feature profile."
            ) from exc
        threshold = self.metadata["threshold"]
        rows = []
        for identifier, score in zip(ids, scores, strict=True):
            alert = bool(score >= threshold)
            rows.append(
                {
                    "transaction_id": str(identifier),
                    "dataset": self.dataset,
                    "feature_profile": self.metadata["feature_profile"],
                    "model_name": self.metadata["model_name"],
                    "model_version": self.metadata["model_version"],
                    "risk_score": float(score),
                    "applied_threshold": threshold,
                    "review_alert": alert,
                    "decision": "manual_review" if alert else "normal_processing",
                }
            )
        return rows


def scoring_session(registry, dataset, version=None, *, history=False):
    cold = dataset == "sparkov" and not history
    metadata, estimator = registry.load(dataset, version, cold=cold)
    if dataset == "sparkov":
        expected = SPARKOV_HISTORY_PROFILE if history else SPARKOV_COLD_PROFILE
        if metadata["feature_profile"] != expected:
            raise InputError(
                "Sparkov bundle does not match request history mode. Select a v0.1.1 model for this mode."
            )
    return ScoringSession(dataset, metadata, estimator)


def csv_chunks(stream, chunk_size):
    """Preserve identifier strings, CSV record boundaries and duplicate headers."""
    reader = csv.reader(stream, strict=True)
    try:
        header = next(reader, [])
        if not header or len(set(header)) != len(header):
            raise InputError("CSV needs a header with distinct column names.")
        found_rows = False
        while rows := list(islice(reader, chunk_size)):
            if any(len(row) != len(header) for row in rows):
                raise InputError("A CSV record has a different width than its header.")
            found_rows = True
            yield pd.DataFrame(rows, columns=header)
        if not found_rows:
            raise InputError("CSV contains no transactions.")
    except (UnicodeError, csv.Error) as exc:
        raise InputError("Invalid UTF-8 CSV.") from exc


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("JSON contains a duplicate field.")
        result[key] = value
    return result


def parse_json(payload):
    try:
        return json.loads(payload, object_pairs_hook=unique_object)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise InputError("Invalid JSON or repeated JSON field.") from exc


def record_frame(records, dataset=None):
    if not records or not all(isinstance(record, dict) for record in records):
        raise InputError("Provide transaction objects.")
    required = set(RAW_FIELDS.get(dataset, ()))
    if any(not required.issubset(record) for record in records):
        raise InputError("Each transaction must supply the required fields.")
    # A ragged JSON list can make pandas coerce an exact integer ID to a float.
    return pd.DataFrame(records, dtype=object)


def replay_clock(dataset, frame, previous_time=None):
    # Sparkov validates its own event clock inside FeatureSession, including ties.
    if dataset == "sparkov":
        return None
    field = {"ulb": "Time", "ieee-cis": "TransactionDT"}.get(dataset)
    if field is None or field not in frame:
        raise InputError("Chronological replay requires a supported event clock.")
    times = pd.to_numeric(frame[field], errors="coerce")
    if (
        not np.isfinite(times).all()
        or not times.is_monotonic_increasing
        or (previous_time is not None and times.iloc[0] < previous_time)
    ):
        raise InputError("Replay must follow event time order.")
    return times.iloc[-1]
