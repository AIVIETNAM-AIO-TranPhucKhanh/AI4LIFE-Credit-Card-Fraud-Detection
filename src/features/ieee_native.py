"""IEEE-CIS transaction-only research profile, using the native anonymized codes."""

import numpy as np
import pandas as pd

KEY, CLOCK, AMOUNT = "TransactionID", "TransactionDT", "TransactionAmt"
CODE_NUMBERS = ["card1", "card2", "card3", "card5", "addr1", "addr2"]
CATEGORICAL = [
    "ProductCD",
    *CODE_NUMBERS,
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    *(f"M{i}" for i in range(1, 10)),
]
MEASURES = [*(f"C{i}" for i in range(1, 15)), *(f"D{i}" for i in (1, 2, 3, 4, 10, 15))]
RAW = [KEY, CLOCK, AMOUNT, *CATEGORICAL, *MEASURES]
OPTIONAL = [
    "dist1",
    "dist2",
    *(f"D{i}" for i in (5, 6, 7, 8, 9, 11, 12, 13, 14)),
    *(f"V{i}" for i in range(1, 340)),
]


def _numeric(series, *, nullable=False):
    clean = series.replace("", np.nan)
    if pd.api.types.is_bool_dtype(clean) or pd.api.types.infer_dtype(
        clean, skipna=True
    ) in ("boolean", "complex", "datetime64", "datetime"):
        raise ValueError(f"Invalid IEEE-CIS numeric field {series.name}")
    if clean.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in clean):
        raise ValueError(f"Invalid IEEE-CIS numeric field {series.name}")
    try:
        values = pd.to_numeric(clean, errors="raise").to_numpy(
            dtype=float, na_value=np.nan
        )
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Invalid IEEE-CIS numeric field {series.name}") from None
    if np.isinf(values).any() or (not nullable and np.isnan(values).any()):
        raise ValueError(f"Invalid IEEE-CIS numeric field {series.name}")
    if np.any(np.abs(values) > np.finfo("float32").max):
        raise ValueError(
            f"IEEE-CIS field exceeds estimator numeric range: {series.name}"
        )
    return values


def ids(frame):
    # Canonical integer keys, including JSON integer and decimal-digit CSV representation.
    keys = frame[KEY].astype("string")
    if keys.isna().any() or not keys.str.fullmatch(r"0|[1-9][0-9]*").all():
        raise ValueError("Invalid IEEE-CIS TransactionID")
    return keys.tolist()


def clocks(series):
    values = _numeric(series)
    if np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("IEEE-CIS TransactionDT must be nonnegative integer seconds")
    return values


def features(frame):
    clocks(frame[CLOCK])
    amount = _numeric(frame[AMOUNT])
    if np.any(amount < 0):
        raise ValueError("IEEE-CIS amount must be nonnegative")
    out = {AMOUNT: amount, "log_amount": np.log1p(amount)}
    for name in MEASURES:
        arr = _numeric(frame[name], nullable=True)
        # A missing indicator distinguishes genuine zeros from missing anonymized measurements.
        out[name] = np.nan_to_num(arr, nan=0.0)
        out[name + "_missing"] = np.isnan(arr).astype("int8")
    for name in CATEGORICAL:
        if name in CODE_NUMBERS:
            values = _numeric(frame[name], nullable=True)
            finite = values[~np.isnan(values)]
            if np.any(finite != np.floor(finite)) or np.any(np.abs(finite) >= 2**53):
                raise ValueError(f"Invalid IEEE-CIS categorical code {name}")
            text = pd.Series(pd.array(values, dtype="Int64"), index=frame.index).astype(
                "string"
            )
        else:
            text = frame[name]
            if not isinstance(text.dtype, pd.StringDtype) and any(
                not isinstance(v, str) for v in text.dropna()
            ):
                raise ValueError(f"Invalid IEEE-CIS category {name}")
            text = text.astype("string").replace("", pd.NA)
        if name == "ProductCD" and text.isna().any():
            raise ValueError("Missing IEEE-CIS ProductCD")
        out[name] = ("v:" + text).fillna("missing")
    return pd.DataFrame(out, index=frame.index)
