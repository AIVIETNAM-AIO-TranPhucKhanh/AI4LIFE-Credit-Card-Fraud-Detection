import pandas as pd

from src.preprocessing.data_checks import TIME_COLUMN


def add_prior_card_count(frame: pd.DataFrame) -> pd.DataFrame:
    """Count earlier transactions per card, grouping equal times together."""
    keys = ["card_id", TIME_COLUMN]
    if frame[keys].isna().any().any():
        raise ValueError("card history requires a card ID and transaction time")
    counts = (
        frame.groupby(keys).size().rename("at_time").reset_index().sort_values(keys)
    )
    counts["prior_card_count"] = (
        counts.groupby("card_id")["at_time"].cumsum() - counts["at_time"]
    )
    return frame.merge(
        counts[keys + ["prior_card_count"]], on=keys, validate="many_to_one"
    )
