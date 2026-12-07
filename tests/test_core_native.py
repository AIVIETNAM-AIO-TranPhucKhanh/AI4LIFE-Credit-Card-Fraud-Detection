# Kiểm thử nguồn phát triển, phép biến đổi đặc trưng và thứ tự thời gian của Core.
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_core_data import PUBLIC_SOURCES, prepare
from src.features.native import RAW_FIELDS, FeatureSession, transaction_ids
from src.preprocessing.development import load_development


def sparkov(offsets):
    start = pd.Timestamp("2020-01-01")
    return pd.DataFrame(
        {
            "trans_num": [f"id-{i}" for i in range(len(offsets))],
            "trans_date_trans_time": [
                (start + pd.Timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
                for t in offsets
            ],
            "category": "food_dining",
            "merchant": "m1",
            "amt": np.arange(1, len(offsets) + 1) * 10.0,
            "cc_num": "004500000000000001",
        }
    )


def ulb(n=20):
    data = pd.DataFrame({col: np.arange(n, dtype=float) for col in RAW_FIELDS["ulb"]})
    data["Class"] = np.arange(n) % 2
    return data


def test_simultaneous_arrivals_session_parity_and_future_invariance():
    frame = sparkov([0, 0, 2, 3, 3, 10])
    frame.loc[2, "cc_num"] = "004500000000000002"
    frame.loc[3, "merchant"] = "new"
    whole = FeatureSession("sparkov").transform(frame)
    session = FeatureSession("sparkov")
    chunked = pd.concat([session.transform(frame.iloc[[i]]) for i in range(len(frame))])
    pd.testing.assert_frame_equal(chunked, whole)
    pd.testing.assert_frame_equal(
        FeatureSession("sparkov").transform(frame.iloc[:4]), whole.iloc[:4]
    )
    assert whole["prior_count"].tolist() == [0, 0, 0, 2, 2, 4]
    assert whole["prior_mean"].tolist() == [-1, -1, -1, 15, 15, 30]
    assert whole["prior_merchant_count"].tolist() == [0, 0, 0, 0, 2, 3]
    assert whole["seconds_since_previous"].tolist() == [-1, -1, -1, 3, 3, 7]


def test_rolling_amount_and_counts_include_left_edge():
    frame = sparkov([0, 3600, 3601, 86400, 86401, 604800, 604801])
    transformed = FeatureSession("sparkov").transform(frame)
    assert transformed["count_1h"].tolist() == [0, 1, 1, 0, 1, 0, 1]
    assert transformed["amount_1h"].tolist() == [0, 10, 20, 0, 40, 0, 60]
    assert transformed["count_24h"].tolist() == [0, 1, 2, 3, 3, 0, 1]
    assert transformed["count_7d"].tolist() == [0, 1, 2, 3, 4, 5, 5]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cc_num", 12345678912345678.0),
        ("cc_num", " "),
        ("amt", -1),
        ("amt", np.nan),
        ("amt", True),
        ("amt", np.inf),
        ("category", None),
        ("trans_date_trans_time", "2020-02-31 10:22:15"),
        ("trans_date_trans_time", "2020-01-02"),
        ("trans_num", "id-0"),
    ],
)
def test_invalid_batches_leave_stream_unchanged(key, value):
    frame = sparkov([0, 1, 2])
    session = FeatureSession("sparkov")
    session.transform(frame.iloc[[0]])
    invalid = frame.iloc[1:].astype(object).copy()
    invalid.loc[invalid.index[-1], key] = value
    with pytest.raises(ValueError):
        session.transform(invalid)
    actual = session.transform(frame.iloc[1:])
    expected = FeatureSession("sparkov").transform(frame).iloc[1:]
    pd.testing.assert_frame_equal(actual, expected)


def test_order_and_duplicate_ids_across_calls():
    frame = sparkov([0, 2, 1])
    session = FeatureSession("sparkov")
    session.transform(frame.iloc[:2])
    with pytest.raises(ValueError, match="order"):
        session.transform(frame.iloc[2:])
    with pytest.raises(ValueError, match="Duplicate"):
        session.transform(frame.iloc[[1]])


def test_pii_ignored_ids_and_labels_never_predictors():
    events = sparkov([0, 5])
    decorated = events.assign(street="ignored", first="ignored", lat=1, merch_long=2)
    actual = FeatureSession("sparkov").transform(decorated)
    pd.testing.assert_frame_equal(actual, FeatureSession("sparkov").transform(events))
    assert set(actual.columns).isdisjoint(
        {"cc_num", "merchant", "trans_num", "is_fraud", "first", "lat", "street"}
    )
    for invalid in [
        events.assign(is_fraud=0),
        events.assign(bank_verified=1),
        events.drop(columns="merchant"),
        events.iloc[:0],
        pd.concat([events, events[["amt"]]], axis=1),
    ]:
        with pytest.raises(ValueError):
            FeatureSession("sparkov").transform(invalid)


def test_ulb_stable_fallback_fingerprint_and_explicit_measured_repeats():
    events = ulb(2).drop(columns="Class")
    assert transaction_ids("ulb", events) == [
        transaction_ids("ulb", events.iloc[[i]])[0] for i in range(2)
    ]
    signed = events.copy()
    signed.loc[0, "V1"] = -0.0
    assert transaction_ids("ulb", events) == transaction_ids("ulb", signed)
    repeated = pd.concat([events.iloc[[0]]] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        FeatureSession("ulb").transform(repeated)
    xs = FeatureSession("ulb").transform(
        repeated.assign(transaction_id=["source-0", "source-1"])
    )
    assert list(xs.columns) == RAW_FIELDS["ulb"][1:]


def test_ulb_quarantine_within_cohort_repeats_and_sealed_labels(
    tmp_path, admit_development_fixture
):
    events = ulb()
    predictors = RAW_FIELDS["ulb"][1:]
    # Within-training repeat retains its distinct row ID; validation duplicate is quarantined.
    events.loc[1, predictors] = events.loc[0, predictors]
    events.loc[12, predictors] = events.loc[0, predictors]
    events["Class"] = events["Class"].astype(object)
    events.loc[16:, "Class"] = "HOLDOUT_POISON"
    path = tmp_path / "creditcard.csv"
    events.to_csv(path, index=False)
    admit_development_fixture("ulb", path)
    a, b, ya, yb, meta = load_development("ulb", path)
    assert (len(a), len(b), len(ya), len(yb)) == (12, 3, 12, 3)
    assert meta["quarantined_rows"] == 1
    assert meta["holdout_rows_by_clock_only"] == 4
    assert set(b["Time"]) == {13.0, 14.0, 15.0}
    assert set(a["transaction_id"]).isdisjoint(b["transaction_id"])
    assert "Class" not in a
    assert meta["source_sha256"] == sha256(path.read_bytes()).hexdigest()


def test_raw_sparkov_calendar_split_and_held_out_file_is_unneeded(
    tmp_path, admit_development_fixture
):
    frame = sparkov([0, 86400 * 30, 86400 * 120, 86400 * 121])
    frame["is_fraud"] = [0, 1, 0, 1]
    path = tmp_path / "fraudTrain.csv"
    frame.sample(frac=1, random_state=2).to_csv(path, index=False)
    admit_development_fixture("sparkov", path)
    forbidden = tmp_path / "fraudTest.csv"
    train, valid, _, _, _ = load_development("sparkov", path)
    assert train["trans_num"].tolist() == ["id-0", "id-1"]
    assert valid["trans_num"].tolist() == ["id-2", "id-3"]
    assert train["cc_num"].iloc[0] == "004500000000000001"
    with pytest.raises(ValueError, match="reserved"):
        load_development("sparkov", forbidden)


def test_prepare_verified_copy_retry_and_mismatch(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"synthetic-file")
    root = tmp_path / "managed"
    digest = sha256(source.read_bytes()).hexdigest()
    monkeypatch.setitem(PUBLIC_SOURCES, "demo", ("x", 1, "test.csv", digest))
    assert prepare("demo", root, source).read_bytes() == source.read_bytes()
    assert prepare("demo", root, source).name == "test.csv"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        prepare("demo", tmp_path / "other", source)
    assert not (tmp_path / "other" / "raw" / "demo").exists()


def test_ulb_estimator_range_and_sparkov_extreme_ratio():
    frame = ulb(1).drop(columns="Class")
    frame.loc[0, "V5"] = 1e100
    with pytest.raises(ValueError, match="numeric range"):
        FeatureSession("ulb").transform(frame)
    tiny_then_large = sparkov([0, 1]).assign(amt=[1e-300, 1e10])
    result = FeatureSession("sparkov").transform(tiny_then_large)
    ratio = float(result["amount_to_prior_mean"].iloc[-1])
    assert ratio > 1e10 and np.isfinite(np.float32(ratio) ** 2)
    with pytest.raises(ValueError, match="numeric range"):
        FeatureSession("sparkov").transform(sparkov([0]).assign(amt=1e100))


def test_development_pins_content_before_parse(tmp_path, admit_development_fixture):
    rows = sparkov([0, 86400 * 30, 86400 * 120, 86400 * 121])
    rows["is_fraud"] = [0, 1, 0, 1]
    normal = tmp_path / "fraudTrain.csv"
    rows.to_csv(normal, index=False)
    admit_development_fixture("sparkov", normal)
    renamed = tmp_path / "approved-copy.csv"
    renamed.write_bytes(normal.read_bytes())
    assert load_development("sparkov", renamed)[-1]["source_id"] == "synthetic-fixture"
    reserved = tmp_path / "fraudTest.csv"
    reserved.write_text("unknown source")
    renamed_holdout = reserved.rename(tmp_path / "renamed-holdout.csv")
    with pytest.raises(ValueError, match="Unapproved.*SHA-256"):
        load_development("sparkov", renamed_holdout)


def test_development_verifies_content_through_symlinks(tmp_path, file_symlink):
    renamed_holdout = tmp_path / "renamed-holdout.csv"
    renamed_holdout.write_text("unknown source")
    alias = tmp_path / "alias.csv"
    file_symlink(alias, renamed_holdout)
    with pytest.raises(ValueError, match="Unapproved.*SHA-256"):
        load_development("sparkov", alias)


@pytest.mark.parametrize("window", [3600, 86400, 604800])
def test_sparkov_exact_window_and_tied_order(window):
    events = sparkov([0, 0, 0, 1, window + 1])
    events["amt"] = [1e16, 1, 1, 1, 1]
    a = FeatureSession("sparkov").transform(events)
    b = FeatureSession("sparkov").transform(events.iloc[[1, 2, 0, 3, 4]])
    pd.testing.assert_frame_equal(a.iloc[3:], b.iloc[3:], check_exact=True)
    name = {3600: "1h", 86400: "24h", 604800: "7d"}[window]
    assert a.iloc[-1][f"count_{name}"] == a.iloc[-1][f"amount_{name}"] == 1
    tiny = sparkov([0, 1, 2])
    tiny["amt"] = [0, 5e-324, 5e-324]
    assert (
        FeatureSession("sparkov").transform(tiny).iloc[-1]["amount_to_prior_mean"] == 2
    )


def test_ulb_shared_and_native_keep_audited_group_start(
    tmp_path, admit_development_fixture
):
    from src.preprocessing.training_data import load_training_splits

    events = ulb().iloc[:13].copy()
    events["Time"] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11]
    path = tmp_path / "raw/ulb/creditcard.csv"
    path.parent.mkdir(parents=True)
    events.to_csv(path, index=False)
    admit_development_fixture("ulb", path)
    a, b, ya, yb, meta = load_development("ulb", path, ulb_cohort="full")
    shared = load_training_splits("ulb", tmp_path, schema="shared")
    assert (len(a), len(b)) == (7, 3)
    for key, frame, labels in (("train", a, ya), ("val", b, yb)):
        assert shared[key]["time_seconds"].tolist() == frame["Time"].tolist()
        assert shared[key]["amount"].tolist() == frame["Amount"].tolist()
        assert shared[key]["is_fraud"].tolist() == labels.tolist()
    assert shared["test"]["time_seconds"].min() == meta["holdout_start_time"] == 10
