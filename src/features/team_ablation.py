"""Matched, prior-only feature arms for the new team development protocol."""

import numpy as np
import pandas as pd

HISTORY_WINDOWS = (3600, 86400, 604800)
ARM_NAMES = ("native", "native_temporal", "native_temporal_history")


def _history(frame):
    columns = {
        f"history_{metric}_{width}s": np.zeros(len(frame), dtype=float)
        for width in HISTORY_WINDOWS
        for metric in ("count", "amount")
    }
    times = frame["time_seconds"].to_numpy(dtype=float)
    values = frame["amount"].to_numpy(dtype=float)
    groups = frame.groupby("entity_id", sort=False).indices
    for entity, positions in groups.items():
        if not str(entity).strip():
            continue
        position_order = np.argsort(times[positions], kind="stable")
        idx = positions[position_order]
        clock = times[idx]
        amounts = values[idx]
        prefix = np.r_[0.0, np.cumsum(amounts)]
        strictly_before = np.searchsorted(clock, clock, side="left")
        for width in HISTORY_WINDOWS:
            oldest = np.searchsorted(clock, clock - width, side="left")
            columns[f"history_count_{width}s"][idx] = strictly_before - oldest
            columns[f"history_amount_{width}s"][idx] = (
                prefix[strictly_before] - prefix[oldest]
            )
    return pd.DataFrame(columns, index=frame.index)


def feature_arms(frame, dataset, numeric, categorical):
    native = pd.DataFrame(index=frame.index)
    for name in numeric:
        native[name] = pd.to_numeric(frame[name], errors="coerce").astype(float)
    for name in categorical:
        values = frame[name].astype("string")
        native[name] = (
            values.mask(values.eq(""), pd.NA)
            .astype(object)
            .where(values.notna() & values.ne(""), np.nan)
        )
    arms = {"native": native}
    if dataset != "s6e11":
        clock = frame["time_seconds"].to_numpy(dtype=float)
        temporal = native.assign(
            clock_hour_sin=np.sin((clock % 86400) * (2 * np.pi / 86400)),
            clock_hour_cos=np.cos((clock % 86400) * (2 * np.pi / 86400)),
            clock_elapsed_days=clock / 86400,
        )
        arms["native_temporal"] = temporal
        if (
            dataset == "sparkov"
            and "entity_id" in frame
            and frame["entity_id"].fillna("").ne("").any()
        ):
            arms["native_temporal_history"] = temporal.join(_history(frame))
    return arms
