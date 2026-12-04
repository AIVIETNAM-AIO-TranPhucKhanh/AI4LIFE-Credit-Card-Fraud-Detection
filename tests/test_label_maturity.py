import pandas as pd
import pytest

from src.evaluation.label_maturity import maturity_mask


def test_assumed_delay_preserves_whole_concurrent_group():
    numeric = pd.DataFrame({"Time": [10, 15, 15, 16]})
    assert maturity_mask("ulb", numeric, 20, 5).tolist() == [True, True, True, False]
    dates = pd.DataFrame(
        {"trans_date_trans_time": ["2020-01-01 00:00:15", "2020-01-01 00:00:16"]}
    )
    assert maturity_mask("sparkov", dates, "2020-01-01 00:00:20", 5).tolist() == [
        True,
        False,
    ]
    with pytest.raises(ValueError):
        maturity_mask("ulb", numeric, 20, -1)
