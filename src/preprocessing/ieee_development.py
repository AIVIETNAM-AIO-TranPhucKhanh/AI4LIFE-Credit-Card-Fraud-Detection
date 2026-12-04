"""Read the local IEEE-CIS training table up to the validation boundary."""

import csv
from contextlib import contextmanager
from zipfile import ZipFile, is_zipfile

import numpy as np
import pandas as pd

from src.features import ieee_native as ieee
from src.preprocessing.training_data import TIME_COLUMN, _fraction_cuts


@contextmanager
def training_table(stream):
    stream.seek(0)
    zipped = is_zipfile(stream)
    stream.seek(0)
    if zipped:
        with (
            ZipFile(stream) as archive,
            archive.open("train_transaction.csv") as handle,
        ):
            yield handle
    else:
        yield stream


def load(path):
    with training_table(path) as handle:
        header = next(csv.reader([handle.readline().decode("utf-8-sig")]), [])
    required = {*ieee.RAW, "isFraud"}
    if (
        not required.issubset(header)
        or len(header) != len(set(header))
        or set(header) - required - set(ieee.OPTIONAL)
    ):
        raise ValueError("Invalid IEEE-CIS training transaction schema")
    with training_table(path) as handle:
        metadata = pd.read_csv(
            handle, usecols=[ieee.CLOCK, ieee.KEY], dtype={ieee.KEY: "string"}
        )
    times = ieee.clocks(metadata[ieee.CLOCK])
    identifiers = ieee.ids(metadata)
    if len(set(identifiers)) != len(identifiers) or np.any(times[1:] < times[:-1]):
        raise ValueError(
            "IEEE-CIS requires unique IDs and the chronologically ordered source"
        )
    start, stop = _fraction_cuts(pd.DataFrame({TIME_COLUMN: times}), (0.70, 0.85))
    with training_table(path) as handle:
        frame = pd.read_csv(
            handle,
            usecols=[*ieee.RAW, "isFraud"],
            nrows=stop,
            keep_default_na=False,
            low_memory=False,
            dtype=dict.fromkeys([ieee.KEY, *ieee.CATEGORICAL], "string"),
        )
    if (
        not np.array_equal(ieee.clocks(frame[ieee.CLOCK]), times[:stop])
        or ieee.ids(frame) != identifiers[:stop]
    ):
        raise ValueError("IEEE-CIS source changed during development loading")
    return (
        frame.iloc[:start],
        frame.iloc[start:],
        "isFraud",
        {
            "protocol": "KAN-36 70/15/15 chronological labeled training table, equal clocks stay together",
            "source_rows": len(times),
            "validation_start_time": int(times[start]),
            "holdout_start_time": int(times[stop]),
            "validation_as_of": int(times[stop]),
            "holdout_rows_by_clock_only": len(times) - stop,
            "holdout": "reserved suffix labels excluded; previous local pilots evaluated their historical holdout",
            "duplicates": "source transaction IDs must be unique",
            "scope": "local noncommercial academic research; transaction table only",
        },
    )
