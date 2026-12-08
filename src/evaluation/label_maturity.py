"""Explicit as-of sensitivity for sources that lack observed confirmation times."""

import numpy as np
import pandas as pd

from src.features.native import _sparkov_dates


def maturity_mask(dataset, frame, as_of, gap_seconds):
    """Eligible if event time + assumed constant delay <= as-of time."""
    if type(gap_seconds) is not int or gap_seconds < 0:
        raise ValueError("Assumed label delay must be nonnegative integer seconds")
    if dataset == "sparkov":
        eligible = _sparkov_dates(frame["trans_date_trans_time"]) <= (
            pd.Timestamp(as_of) - pd.Timedelta(seconds=gap_seconds)
        )
    else:
        field = {"ulb": "Time", "ieee-cis": "TransactionDT"}[dataset]
        eligible = frame[field] <= as_of - gap_seconds
    return np.asarray(eligible, dtype=bool)
