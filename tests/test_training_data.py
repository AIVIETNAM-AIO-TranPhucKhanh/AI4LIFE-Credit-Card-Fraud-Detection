# Kiểm thử cách đọc dữ liệu, cấu trúc cột và ranh giới thời gian giữa các tập.
import csv
import json

import pandas as pd
import pytest

from src.preprocessing.ieee_cis import load_ieee_cis
from src.preprocessing.sparkov import load_sparkov
from src.preprocessing.training_data import (
    SOURCE_FILES,
    load_prepared_split,
    load_training_splits,
    write_training_splits,
)
from src.preprocessing.ulb import load_ulb

ULB_HEADER = ("Time", "V1", "Amount", "Class")
SPARKOV_HEADER = ("trans_date_trans_time", "cc_num", "merchant", "amt", "is_fraud", "trans_num")
IEEE_HEADER = ("TransactionID", "TransactionDT", "TransactionAmt", "card1", "isFraud")
SHARED_COLUMNS = {"transaction_id", "time_seconds", "amount", "is_fraud"}

def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

def assert_training_splits(splits, expected_times, expected_amounts, expected_frauds):
    assert list(splits) == ["train", "val", "test"]
    for split in splits.values():
        assert SHARED_COLUMNS <= set(split.columns)
        assert not split.empty
        assert split["time_seconds"].is_monotonic_increasing
        assert set(split["is_fraud"]) <= {0, 1}

    train, val, test = splits.values()
    assert train["time_seconds"].max() < val["time_seconds"].min()
    assert val["time_seconds"].max() < test["time_seconds"].min()

    joined = pd.concat(splits.values(), ignore_index=True)
    assert joined["transaction_id"].is_unique
    assert joined["time_seconds"].tolist() == expected_times
    assert sorted(joined["amount"]) == expected_amounts
    assert joined["is_fraud"].sum() == expected_frauds

def assert_native_splits(native, shared, native_columns, native_amount, native_label):
    assert list(native) == list(shared)
    for name, native_frame in native.items():
        common = shared[name]
        assert set(native_frame.columns) == {*native_columns, *common.columns}
        assert native_frame["transaction_id"].tolist() == common["transaction_id"].tolist()
        assert native_frame["time_seconds"].tolist() == common["time_seconds"].tolist()
        assert native_frame[native_amount].tolist() == common["amount"].tolist()
        assert native_frame[native_label].tolist() == common["is_fraud"].tolist()

def test_ulb_loads_full_source_and_keeps_timestamps_together(tmp_path):
    times = [86200, 200, 90000, 64800, 86400, 70000, 64800, 400, 120000, 300, 64799, 80000]
    rows = [(time, position / 10, position + 1.25, position % 2) for position, time in enumerate(times)]
    write_csv(tmp_path / "raw/ulb/creditcard.csv", ULB_HEADER, rows)

    full = load_ulb(tmp_path)
    assert list(full.columns) == list(ULB_HEADER)
    assert len(full) == len(rows)

    splits = load_training_splits("ulb", tmp_path)
    expected_times = sorted(times)
    expected_amounts = sorted(row[2] for row in rows)
    assert_training_splits(splits, expected_times, expected_amounts, expected_frauds=6)
    assert [len(split) for split in splits.values()] == [4, 5, 3]
    assert splits["val"]["time_seconds"].tolist().count(64800) == 2
    assert "entity_id" not in splits["train"]
    assert_native_splits(load_training_splits("ulb", tmp_path, schema="native"), splits, ULB_HEADER, "Amount", "Class")

def test_sparkov_reserves_official_test_and_retains_card_ids(tmp_path):
    raw_dir = tmp_path / "raw/sparkov"
    dates = [
        *(f"2020-01-01 00:00:{second:02}" for second in range(1, 6)),
        "2020-01-31 23:59:59",
        "2020-02-01 00:00:00",
        "2020-02-01 00:00:00",
        "2020-04-30 23:59:59",
        "2020-05-01 00:00:00",
    ]
    train_rows = [
        (date, "0001", "merchant_a", index + 1.25, index % 2, f"train-{index}")
        for index, date in reversed(list(enumerate(dates)))
    ]
    test_rows = [
        ("2020-05-02 00:00:01", "0001", "merchant_b", 20.25, 0, "test-1"),
        ("2020-05-02 00:00:00", "0002", "merchant_c", 19.25, 1, "test-0"),
    ]
    write_csv(raw_dir / "fraudTrain.csv", SPARKOV_HEADER, train_rows)
    write_csv(raw_dir / "fraudTest.csv", SPARKOV_HEADER, test_rows)

    full_train, full_test = load_sparkov(tmp_path)
    assert list(full_train.columns) == list(full_test.columns) == list(SPARKOV_HEADER)
    assert len(full_train) == len(train_rows)
    assert sorted(full_test["cc_num"]) == ["0001", "0002"]

    splits = load_training_splits("sparkov", tmp_path)
    all_times = [pd.Timestamp(row[0]) for row in train_rows + test_rows]
    expected_times = sorted((time - min(all_times)).total_seconds() for time in all_times)
    expected_amounts = sorted(row[3] for row in train_rows + test_rows)
    assert_training_splits(splits, expected_times, expected_amounts, expected_frauds=6)
    assert [len(split) for split in splits.values()] == [6, 4, 2]
    assert splits["test"]["amount"].tolist() == [19.25, 20.25]
    assert splits["test"]["transaction_id"].tolist() == ["test-0", "test-1"]
    assert splits["test"]["entity_id"].tolist() == ["0002", "0001"]
    native = load_training_splits("sparkov", tmp_path, schema="native")
    assert_native_splits(native, splits, SPARKOV_HEADER, "amt", "is_fraud")
    assert native["val"]["trans_date_trans_time"].astype(str).str.startswith("2020-02-01").sum() == 2

def test_ieee_loads_transactions_with_optional_identity_and_splits_labeled_rows(tmp_path):
    raw_dir = tmp_path / "raw/ieee-cis"
    rows = [(100 + i, 1000 + 10 * i, i + 1.25, 123, i % 2) for i in reversed(range(10))]
    write_csv(raw_dir / "train_transaction.csv", IEEE_HEADER, rows)
    write_csv(raw_dir / "train_identity.csv", ("TransactionID", "DeviceType"), [(100, "desktop"), (999, "mobile")])
    write_csv(raw_dir / "test_transaction.csv", IEEE_HEADER[:-1], [(200, 100_000, 999.25, 123)])

    full = load_ieee_cis(tmp_path)
    assert len(full) == len(rows)
    assert "card1" in full.columns
    identity = full.set_index(full["TransactionID"].astype(str))["DeviceType"]
    assert identity.loc["100"] == "desktop"
    assert pd.isna(identity.loc["101"])
    assert "999" not in identity.index

    splits = load_training_splits("ieee-cis", tmp_path)
    expected_amounts = sorted(row[2] for row in rows)
    assert_training_splits(splits, list(range(1000, 1100, 10)), expected_amounts, expected_frauds=5)
    assert len(splits["train"]) == 7
    native = load_training_splits("ieee-cis", tmp_path, schema="native")
    assert_native_splits(native, splits, (*IEEE_HEADER, "DeviceType"), "TransactionAmt", "isFraud")
    assert native["train"]["DeviceType"].dropna().tolist() == ["desktop"]

@pytest.mark.parametrize(("time", "label"), [("bad", 0), ("", 0), (10, 2), (10, "")])
def test_ulb_rejects_invalid_times_and_labels(tmp_path, time, label):
    rows = [(0, 0, 10, 0), (time, 0, 20, label), (20, 0, 30, 1), (30, 0, 40, 0)]
    write_csv(tmp_path / "raw/ulb/creditcard.csv", ULB_HEADER, rows)

    with pytest.raises(ValueError):
        load_training_splits("ulb", tmp_path)

def test_split_requires_enough_distinct_timestamps(tmp_path):
    rows = [(0, 0, 10, 0), (0, 0, 20, 1), (10, 0, 30, 0), (10, 0, 40, 1)]
    write_csv(tmp_path / "raw/ulb/creditcard.csv", ULB_HEADER, rows)

    with pytest.raises(ValueError):
        load_training_splits("ulb", tmp_path)

def test_sparkov_merges_before_splitting_equal_times(tmp_path):
    raw_dir = tmp_path / "raw/sparkov"
    train_rows = [(f"2020-0{month}-01 00:00:00", "0001", "merchant_a", 10, 0, f"train-{month}") for month in range(1, 6)]
    test_rows = [(train_rows[-1][0], "0001", "merchant_b", 20, 1, "test-0")]
    write_csv(raw_dir / "fraudTrain.csv", SPARKOV_HEADER, train_rows)
    write_csv(raw_dir / "fraudTest.csv", SPARKOV_HEADER, test_rows)

    splits = load_training_splits("sparkov", tmp_path)
    assert set(splits["test"]["transaction_id"]) == {"train-5", "test-0"}
    assert splits["val"]["event_time"].max() < splits["test"]["event_time"].min()

@pytest.mark.parametrize("transaction_id", ["train-0", ""])
def test_sparkov_checks_transaction_ids_across_original_files(tmp_path, transaction_id):
    raw_dir = tmp_path / "raw/sparkov"
    train_rows = [
        ("2020-01-01 00:00:00", "0001", "merchant_a", 10, 0, "train-0"),
        ("2020-05-01 00:00:00", "0001", "merchant_a", 10, 1, "train-1"),
    ]
    test_rows = [("2020-06-01 00:00:00", "0001", "merchant_b", 20, 1, transaction_id)]
    write_csv(raw_dir / "fraudTrain.csv", SPARKOV_HEADER, train_rows)
    write_csv(raw_dir / "fraudTest.csv", SPARKOV_HEADER, test_rows)

    with pytest.raises(ValueError, match="trans_num"):
        load_training_splits("sparkov", tmp_path)

@pytest.mark.parametrize("transaction_id", [100, ""])
def test_ieee_checks_transaction_ids_before_shared_split(tmp_path, transaction_id):
    raw_dir = tmp_path / "raw/ieee-cis"
    rows = [(100, 1000, 10, 123, 0), (101, 1010, 20, 123, 1), (transaction_id, 1020, 30, 123, 0)]
    write_csv(raw_dir / "train_transaction.csv", IEEE_HEADER, rows)

    with pytest.raises(ValueError, match="TransactionID"):
        load_training_splits("ieee-cis", tmp_path)

@pytest.mark.parametrize("bad_source", ["transaction", "identity"])
def test_ieee_full_loader_rejects_missing_id_in_either_table(tmp_path, bad_source):
    raw_dir = tmp_path / "raw/ieee-cis"
    transaction_id = "" if bad_source == "transaction" else 100
    identity_id = "" if bad_source == "identity" else 100
    write_csv(raw_dir / "train_transaction.csv", IEEE_HEADER, [(transaction_id, 1000, 10, 123, 0)])
    write_csv(raw_dir / "train_identity.csv", ("TransactionID", "DeviceType"), [(identity_id, "desktop")])

    with pytest.raises(ValueError, match="TransactionID"):
        load_ieee_cis(tmp_path)

def test_written_splits_include_manifest_and_refresh_when_raw_changes(tmp_path):
    source = tmp_path / "raw/ulb/creditcard.csv"
    times = [0, 100, 64799, 64800, 64800, 80000, 86399, 86400, 90000, 160000]
    original = [(time, i / 10, i + 0.25, i % 2) for i, time in enumerate(times)]
    write_csv(source, ULB_HEADER, original)

    output = write_training_splits("ulb", tmp_path)
    assert write_training_splits("ulb", tmp_path) == output
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "ulb"
    assert manifest["time"]["origin"] == 0
    assert manifest["currency"] == "EUR"
    assert manifest["cutoffs_seconds"] == {"val": 64800, "test": 86400}
    assert len(manifest["source"]["files"][0]["sha256"]) == 64
    assert manifest["features"]["numeric"] == ["amount", "V1"]
    assert "V2" in manifest["missing"]["absent_optional_columns"]
    for name in ("train", "val", "test"):
        data = load_prepared_split("ulb", output, name)
        stats = manifest["splits"][name]
        assert stats["rows"] == len(data)
        assert stats["frauds"] == data["is_fraud"].sum()
        assert stats["fraud_rate"] == pytest.approx(data["is_fraud"].mean())
        assert stats["first_time_seconds"] == data["time_seconds"].min()
        assert stats["last_time_seconds"] == data["time_seconds"].max()

    assert manifest["splits"]["test"]["role"] == "final_test"
    write_csv(source, ULB_HEADER, [*original, (170000, 1.5, 999.25, 1)])
    refreshed = write_training_splits("ulb", tmp_path)
    assert refreshed != output
    assert pd.read_csv(refreshed / "test.csv")["amount"].tolist()[-1] == 999.25

def test_standard_csv_preserves_transaction_ids_and_categorical_tokens(tmp_path):
    codes = ["001", "NA", "", "010"] * 5
    rows = [
        (f"{index:04d}", index, 10, code, index % 2)
        for index, code in enumerate(codes)
    ]
    raw = tmp_path / "raw/ieee-cis/train_transaction.csv"
    write_csv(raw, IEEE_HEADER, rows)

    output = write_training_splits("ieee-cis", tmp_path)
    train = load_prepared_split("ieee-cis", output, "train")
    validation = load_prepared_split("ieee-cis", output, "val")

    assert train["transaction_id"].tolist() == [f"{i:04d}" for i in range(14)]
    assert train["card1"].fillna("").tolist() == codes[:14]
    assert validation["card1"].fillna("").tolist() == codes[14:17]
    assert pd.isna(train["card1"].iat[2])


def test_s6e11_stratifies_by_label_without_using_a_clock(tmp_path):
    directory = tmp_path / "raw" / "s6e11"
    header = ("id", "amount_usd", "is_fraud", "channel", "time_of_day_hour", "merchant_risk_score")
    rows = [(f"{i:04}", i + 0.25, int(i % 5 == 0), "POS" if i % 2 else "Online", i % 24, 99) for i in range(120)]
    write_csv(directory / "train.csv", header, rows)
    write_csv(directory / "test.csv", header, [("unlabeled-competition", 99, "", "", 4, 100)])

    output = write_training_splits("s6e11", tmp_path)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_strategy"]["method"] == "stratified"
    assert manifest["split_strategy"]["seed"] == 42
    assert manifest["cutoffs_seconds"] is None
    assert manifest["time"]["kind"] == "unavailable"
    assert manifest["features"]["categorical"] == ["channel"]
    assert manifest["features"]["numeric"] == ["amount", "time_of_day_hour"]
    result = {name: load_prepared_split("s6e11", output, name) for name in ("train", "val", "test")}
    ids = pd.concat(result.values())["transaction_id"]
    assert ids.is_unique and set(ids) == {row[0] for row in rows}
    for split in result.values():
        assert split["is_fraud"].mean() == pytest.approx(0.2, abs=0.03)
        assert split["time_seconds"].isna().all()
        assert "merchant_risk_score" not in split
    write_csv(directory / "train.csv", header, list(reversed(rows)))
    reshuffled = load_training_splits("s6e11", tmp_path)
    for name, split in result.items():
        assert split["transaction_id"].tolist() == reshuffled[name]["transaction_id"].tolist()

def test_cardhistory_retains_source_membership_and_streams_parquet(tmp_path):
    directory = tmp_path / "raw" / "cardhistory-fraud"
    for index, filename in enumerate(SOURCE_FILES["cardhistory-fraud"]):
        path = directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "row_id": [3 * index + i for i in range(3)],
            "card": [10, 10, 10],
            "timestamp": pd.to_datetime(["2018-01-01", "2018-01-01", "2018-07-01"]),
            "amount": [0.0, -0.5, 10.0],
            "is_fraud": [0, 1, 0],
            "use_chip": ["Chip Transaction", "Swipe Transaction", "Online Transaction"],
            "mcc": [123, 234, 345],
            "scenario": ["legit", "test pattern", "legit"],
            "split": pd.Categorical(["train", "validation", "test"]),
        }).to_parquet(path, index=False)
    output = write_training_splits("cardhistory-fraud", tmp_path)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_strategy"]["method"] == "source"
    assert manifest["splits"]["train"]["last_time_seconds"] == manifest["splits"]["val"]["first_time_seconds"]
    assert manifest["features"]["categorical"] == ["use_chip", "mcc"]
    validation = load_prepared_split("cardhistory-fraud", output, "val")
    assert validation["transaction_id"].tolist() == [str(3 * i + 1) for i in range(len(SOURCE_FILES["cardhistory-fraud"]))]
    assert validation["entity_id"].eq("10").all()
    assert validation["amount"].eq(-0.5).all()
    assert "scenario" not in validation
