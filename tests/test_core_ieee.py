import numpy as np
import pandas as pd
import pytest

from src.features import ieee_native as ieee
from src.features.native import FeatureSession
from src.preprocessing.development import load_development


def frame(n=100):
    tx = pd.DataFrame({key: [None] * n for key in ieee.RAW})
    tx[ieee.KEY] = np.arange(n)
    tx[ieee.CLOCK] = np.arange(n) // 2
    tx[ieee.AMOUNT] = 20.5
    tx["ProductCD"] = "W"
    return tx


def test_ieee_split_and_holdout_label_exclusion(tmp_path, admit_development_fixture):
    raw = frame()
    raw["isFraud"] = ["1" if i % 10 == 0 else "0" for i in range(100)]
    raw.loc[86:, "isFraud"] = "never parse"
    path = tmp_path / "train_transaction.csv"
    raw.to_csv(path, index=False)
    admit_development_fixture("ieee-cis", path)
    train, valid, _, _, manifest = load_development("ieee-cis", path)
    assert (
        train.TransactionDT.max()
        < valid.TransactionDT.min()
        <= valid.TransactionDT.max()
        < manifest["holdout_start_time"]
    )
    assert (
        len(train) == 70
        and len(valid) == 14
        and manifest["holdout_rows_by_clock_only"] == 16
    )
    profile = FeatureSession("ieee-cis").transform(valid)
    assert not {ieee.KEY, ieee.CLOCK, "isFraud"} & set(profile)
    assert profile["C1_missing"].eq(1).all()
    valid.loc[0, "C1"] = "0" if pd.api.types.is_string_dtype(valid["C1"]) else 0
    valid.loc[0, "ProductCD"] = "novel"
    feat = FeatureSession("ieee-cis").transform(valid)
    assert feat.loc[0, "C1_missing"] == 0
    assert feat.loc[0, "ProductCD"] == "v:novel"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("TransactionID", "01"),
        ("TransactionDT", -2),
        ("TransactionAmt", float("inf")),
        ("ProductCD", None),
        ("card2", 1.5),
        ("C2", "oops"),
    ],
)
def test_ieee_rejects_invalid_native_values(key, value):
    tx = frame(1).astype(object)
    tx.loc[0, key] = value
    with pytest.raises(ValueError):
        FeatureSession("ieee-cis").transform(tx)


def test_missing_nullable_key_in_one_json_record():
    from src.pipeline.inference import InputError, record_frame

    records = frame(2).to_dict("records")
    del records[1]["C1"]
    with pytest.raises(InputError):
        record_frame(records, "ieee-cis")


def test_ieee_literal_na_matches_inference_csv(tmp_path, admit_development_fixture):
    raw = frame()
    raw["isFraud"] = 0
    raw.loc[72, "card4"] = "NA"
    path = tmp_path / "train_transaction.csv"
    raw.to_csv(path, index=False)
    admit_development_fixture("ieee-cis", path)
    _, valid, *_rest = load_development("ieee-cis", path)
    fitting = FeatureSession("ieee-cis").transform(valid).loc[2, "card4"]
    serving = (
        FeatureSession("ieee-cis")
        .transform(raw.drop(columns="isFraud").iloc[[72]])
        .iloc[0]["card4"]
    )
    assert fitting == serving == "v:NA"
