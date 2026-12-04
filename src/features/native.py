"""Dataset-specific training and serving transformations for the v1 native profiles."""

from collections import Counter, deque
from dataclasses import dataclass, field
from hashlib import blake2b
from numbers import Integral

import numpy as np
import pandas as pd

from src.features import ieee_native

ULB_PREDICTORS = [*(f"V{i}" for i in range(1, 29)), "Amount"]
RAW_FIELDS = {
    "ieee-cis": ieee_native.RAW,
    "ulb": ["Time", *ULB_PREDICTORS],
    "sparkov": [
        "trans_num",
        "trans_date_trans_time",
        "cc_num",
        "merchant",
        "category",
        "amt",
    ],
}
OPTIONAL_FIELDS = {
    "ieee-cis": ieee_native.OPTIONAL,
    "ulb": ["transaction_id"],
    "sparkov": [
        "",
        "Unnamed: 0",
        "first",
        "last",
        "gender",
        "street",
        "city",
        "state",
        "zip",
        "lat",
        "long",
        "city_pop",
        "job",
        "dob",
        "unix_time",
        "merch_lat",
        "merch_long",
    ],
}
CATEGORICAL = {"ieee-cis": ieee_native.CATEGORICAL, "ulb": [], "sparkov": ["category"]}
WINDOWS = (3600, 86400, 604800)
SPARKOV_COLD_PROFILE = "sparkov-cold-v1"
SPARKOV_HISTORY_PROFILE = "sparkov-history-v2"
# Every finite binary64 value is an integer multiple of 2**-1074.
_FLOAT_UNITS = 1 << 1074


# Tree estimators may cast their inputs to float32. Bound observed inputs and
# derived sums/ratios so even their elementwise squares are representable.
FEATURE_LIMIT = float(np.sqrt(np.finfo("float32").max))
HISTORY_NAMES = [
    "count_1h",
    "amount_1h",
    "count_24h",
    "amount_24h",
    "count_7d",
    "amount_7d",
    "prior_count",
    "prior_mean",
    "amount_to_prior_mean",
    "seconds_since_previous",
    "prior_merchant_count",
    "new_merchant",
]


def _amount_units(amount):
    numerator, denominator = amount.as_integer_ratio()
    return numerator << (_FLOAT_UNITS.bit_length() - denominator.bit_length())


def _check_schema(dataset, frame):
    if dataset not in RAW_FIELDS:
        raise ValueError("Unsupported dataset")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("A nonempty transaction table is required")
    required = set(RAW_FIELDS[dataset])
    allowed = required.union(OPTIONAL_FIELDS[dataset])
    if (
        not frame.columns.is_unique
        or not required.issubset(frame.columns)
        or set(frame.columns) - allowed
    ):
        raise ValueError(
            f"Invalid {dataset} schema: unexpected, missing or duplicate fields"
        )


def _number(column):
    if (
        pd.api.types.is_bool_dtype(column)
        or pd.api.types.is_complex_dtype(column)
        or pd.api.types.is_datetime64_any_dtype(column)
        or pd.api.types.is_timedelta64_dtype(column)
    ):
        raise ValueError(f"{column.name} requires finite real numbers")
    if not pd.api.types.is_numeric_dtype(column) and any(
        isinstance(value, (bool, np.bool_, complex, np.complexfloating))
        for value in column
    ):
        raise ValueError(f"{column.name} requires finite real numbers")
    try:
        values = pd.to_numeric(column, errors="raise").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{column.name} requires finite real numbers") from None
    if not np.isfinite(values).all():
        raise ValueError(f"{column.name} requires finite real numbers")
    return values


def _tokens(series, allow_int=False):
    """Keep string identities exact. Floating-point card IDs may already have lost precision."""
    if series.isna().any():
        raise ValueError(f"{series.name} must be present")
    if pd.api.types.is_object_dtype(series.dtype) or not isinstance(
        series.dtype, pd.StringDtype
    ):
        permitted = (str, Integral) if allow_int else (str,)
        if any(
            not isinstance(v, permitted) or isinstance(v, (bool, np.bool_))
            for v in series
        ):
            raise ValueError(f"Invalid {series.name} type")
    values = series.astype("string")
    if values.str.strip().eq("").any() or values.ne(values.str.strip()).any():
        raise ValueError(f"Invalid blank or padded {series.name}")
    return values


def _ulb_values(frame):
    values = pd.DataFrame(
        {key: _number(frame[key]) for key in RAW_FIELDS["ulb"]}, index=frame.index
    )
    if (values[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time and Amount must be nonnegative")
    predictors = values[ULB_PREDICTORS].to_numpy()
    if (predictors > FEATURE_LIMIT).any() or (predictors < -FEATURE_LIMIT).any():
        raise ValueError("ULB predictors exceed the supported estimator numeric range")
    return values


def _fingerprints(values):
    # KAN-4 signed-zero normalization; hash the input in a fixed byte order.
    arr = np.array(values, dtype="<f8", order="C", copy=True)
    arr[arr == 0] = 0.0
    return ["ulb-" + blake2b(row, digest_size=16).hexdigest() for row in arr]


def transaction_ids(dataset, frame):
    _check_schema(dataset, frame)
    if dataset == "ieee-cis":
        return ieee_native.ids(frame)
    if dataset == "ulb":
        if "transaction_id" in frame:
            return _tokens(frame["transaction_id"], allow_int=True).tolist()
        return _fingerprints(_ulb_values(frame))
    return _tokens(frame["trans_num"]).tolist()


def _sparkov_dates(column):
    if not pd.api.types.is_datetime64_any_dtype(column):
        text = column.astype("string")
        if not text.str.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}", na=False
        ).all():
            raise ValueError(
                "Invalid trans_date_trans_time; expected YYYY-MM-DD HH:MM:SS"
            )
    try:
        dates = pd.to_datetime(column, format="%Y-%m-%d %H:%M:%S", errors="raise")
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "Invalid trans_date_trans_time; expected YYYY-MM-DD HH:MM:SS"
        ) from None
    if (
        dates.isna().any()
        or dates.dt.tz is not None
        or not dates.eq(dates.dt.floor("s")).all()
    ):
        raise ValueError("A timezone-naive Sparkov event timestamp is required")
    return dates


@dataclass
class _History:
    """All state here represents transactions strictly before the session watermark."""

    windows: list = field(default_factory=lambda: [deque() for _ in WINDOWS])
    sums: list = field(default_factory=lambda: [0] * len(WINDOWS))
    count: int = 0
    total: int = 0
    previous: int = 0
    merchants: Counter = field(default_factory=Counter)

    def add(self, timestamp, amount, merchant):
        self.count += 1
        self.total += amount
        self.previous = timestamp
        self.merchants[merchant] += 1
        event = (timestamp, amount)
        for i, queue in enumerate(self.windows):
            queue.append(event)
            self.sums[i] += amount

    def features(self, timestamp, amount, merchant):
        row = []
        for i, (width, queue) in enumerate(zip(WINDOWS, self.windows, strict=True)):
            while queue and queue[0][0] < timestamp - width:
                self.sums[i] -= queue.popleft()[1]
            if not queue:
                self.sums[i] = 0
            row.extend((len(queue), min(FEATURE_LIMIT, self.sums[i] / _FLOAT_UNITS)))
        mean = self.total / (_FLOAT_UNITS * self.count) if self.count else -1.0
        ratio = -1.0
        if self.total:
            numerator = amount * self.count
            ratio = (
                FEATURE_LIMIT
                if numerator >= self.total * int(FEATURE_LIMIT)
                else numerator / self.total
            )
        frequency = self.merchants[merchant]
        row.extend(
            (
                self.count,
                mean,
                ratio,
                timestamp - self.previous if self.count else -1.0,
                frequency,
                int(frequency == 0),
            )
        )
        return row


class FeatureSession:
    """Use a new instance for an independent stream. A complete invalid input fails before mutation."""

    def __init__(self, dataset, *, sparkov_history=True):
        if dataset not in RAW_FIELDS:
            raise ValueError("Unsupported dataset")
        self.dataset = dataset
        self.sparkov_history = sparkov_history
        self._seen = set()
        self._cards = {}
        self._pending = []
        self._watermark = None

    def transform(self, frame):
        _check_schema(self.dataset, frame)
        ids = transaction_ids(self.dataset, frame)
        unique = set(ids)
        if len(unique) != len(ids) or not self._seen.isdisjoint(unique):
            raise ValueError("Duplicate transaction ID in stream")
        if self.dataset == "ulb":
            result = _ulb_values(frame)[ULB_PREDICTORS]
        else:
            result = (
                self._sparkov_features(frame)
                if self.dataset == "sparkov"
                else ieee_native.features(frame)
            )
        self._seen.update(unique)
        return result

    def _sparkov_features(self, frame):
        dates = _sparkov_dates(frame["trans_date_trans_time"])
        ticks = dates.to_numpy(dtype="datetime64[s]").astype("int64")
        amounts = _number(frame["amt"])
        if (amounts < 0).any() or (amounts > FEATURE_LIMIT).any():
            raise ValueError(
                "Sparkov amt must be nonnegative and fit the tree estimator numeric range"
            )
        cards = _tokens(frame["cc_num"], allow_int=True).tolist()
        merchants = _tokens(frame["merchant"]).tolist()
        categories = _tokens(frame["category"])
        hours = dates.dt.hour.to_numpy()
        contemporary = pd.DataFrame(
            {
                "amt": amounts,
                "log_amount": np.log1p(amounts),
                "category": categories,
                "is_online": categories.str.endswith("_net").astype(int),
                "hour": hours,
                "day_of_week": dates.dt.day_of_week,
                "is_night": (hours < 6) | (hours >= 22),
            },
            index=frame.index,
        )
        if not self.sparkov_history:
            return contemporary
        if (ticks[1:] < ticks[:-1]).any() or (
            self._watermark is not None and ticks[0] < self._watermark
        ):
            raise ValueError("Sparkov stream must be in nondecreasing event-time order")
        history_values = np.empty((len(frame), len(HISTORY_NAMES)))
        for i, (tick, card, amount, merchant) in enumerate(
            zip(ticks.tolist(), cards, amounts.tolist(), merchants, strict=True)
        ):
            amount = _amount_units(amount)
            if tick != self._watermark:
                for account, past_amount, destination in self._pending:
                    self._cards[account].add(self._watermark, past_amount, destination)
                self._pending.clear()
                self._watermark = tick
            if card not in self._cards:
                self._cards[card] = _History()
            history_values[i] = self._cards[card].features(tick, amount, merchant)
            self._pending.append((card, amount, merchant))
        history = pd.DataFrame(history_values, columns=HISTORY_NAMES, index=frame.index)
        return pd.concat([contemporary, history], axis=1)
