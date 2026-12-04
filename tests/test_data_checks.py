from pathlib import Path

import pandas as pd
import pytest

from config.ml_checks import LABELS, SOURCE_LABEL_COLUMNS
from src.features.card_history import add_prior_card_count
from src.preprocessing.data_checks import (
    chronological_split,
    feature_matrix,
    normalize_labels,
    read_canonical_table,
    validate_transactions,
)


@pytest.mark.parametrize("dataset", SOURCE_LABEL_COLUMNS)
def test_standard_training_labels(dataset):
    source_column = SOURCE_LABEL_COLUMNS[dataset]
    source_values = {
        "s6e11": [0.0, 1.0],
        "financial-transactions": ["No", "Yes"],
        "tabformer": [" No ", " YES "],
    }
    raw = pd.DataFrame({source_column: source_values.get(dataset, [0, 1])})

    result = normalize_labels(raw, dataset)

    assert result.name == "is_fraud"
    assert result.tolist() == [LABELS["legitimate"], LABELS["fraud"]]


def test_training_codes_can_be_changed():
    raw = pd.DataFrame({"Class": [0, 1]})
    labels = {"legitimate": 3, "fraud": 8}

    assert normalize_labels(raw, "ulb", labels).tolist() == [3, 8]


@pytest.mark.parametrize("bad", ["2", "", None, "pending"])
def test_invalid_source_labels_fail(bad):
    with pytest.raises(ValueError, match="missing or invalid"):
        normalize_labels(pd.DataFrame({"Class": ["0", bad]}), "ulb")


@pytest.mark.parametrize(
    ("dataset", "relative_path"),
    [
        ("ulb", "ulb/creditcard.csv"),
        ("sparkov", "sparkov/fraudTrain.csv"),
        ("sparkov", "sparkov/fraudTest.csv"),
    ],
)
def test_checked_in_sample_labels(dataset, relative_path):
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "samples" / relative_path
    column = SOURCE_LABEL_COLUMNS[dataset]
    raw = pd.read_csv(path, usecols=[column], dtype="string")

    result = normalize_labels(raw, dataset)

    assert len(result) == len(raw)
    assert set(result) == set(LABELS.values())


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "time_seconds": [0, 1, 2, 2, 4],
            "is_fraud": [
                LABELS["legitimate"],
                LABELS["fraud"],
                LABELS["legitimate"],
                LABELS["fraud"],
                LABELS["legitimate"],
            ],
            "amount": [10, 20, 30, 40, 50],
        }
    )


def test_time_split_keeps_equal_times_together(transactions):
    validate_transactions(transactions, ["amount"])
    parts = chronological_split(transactions, (2, 4, 6))

    assert parts["train"]["amount"].tolist() == [10, 20]
    assert parts["validation"]["amount"].tolist() == [30, 40]
    assert parts["holdout"]["amount"].tolist() == [50]
    for left, right in [("train", "validation"), ("validation", "holdout")]:
        assert parts[left]["time_seconds"].max() < parts[right]["time_seconds"].min()


def test_missing_shared_field_fails(transactions):
    with pytest.raises(ValueError, match="missing shared columns"):
        validate_transactions(transactions.drop(columns="amount"), ["amount"])


def test_assumed_label_delay_blocks_immature_training_labels(transactions):
    with pytest.raises(ValueError, match="train: labels may be immature"):
        chronological_split(transactions, (2, 4, 6), label_delay_seconds=1)


@pytest.mark.parametrize("kind", ["csv", "parquet"])
def test_reader_projects_only_the_three_shared_fields(tmp_path, transactions, kind):
    path = tmp_path / f"transactions.{kind}"
    source = transactions.assign(scenario_id=1)
    if kind == "csv":
        source.to_csv(path, index=False)
    else:
        source.to_parquet(path, index=False)

    actual = read_canonical_table(path)
    pd.testing.assert_frame_equal(actual[transactions.columns], transactions)
    assert set(actual.columns) == {"time_seconds", "amount", "is_fraud"}


def test_target_and_unapproved_fields_are_excluded(transactions):
    transactions["chargeback_result"] = 1

    assert list(feature_matrix(transactions, ["amount"])) == ["amount"]
    with pytest.raises(ValueError, match="label or split metadata"):
        feature_matrix(transactions, ["amount", "is_fraud"])
    transactions["scenario_id"] = 1
    with pytest.raises(ValueError, match="label or split metadata"):
        feature_matrix(transactions, ["amount", "scenario_id"])


def test_future_and_simultaneous_rows_do_not_leak_into_history():
    past = pd.DataFrame({"card_id": ["x", "x", "x"], "time_seconds": [10, 20, 20]})
    future = pd.DataFrame({"card_id": ["x"], "time_seconds": [30]})

    original = add_prior_card_count(past)["prior_card_count"]
    with_future = add_prior_card_count(pd.concat([past, future], ignore_index=True))

    assert original.tolist() == [0, 1, 1]
    assert with_future["prior_card_count"].tolist() == [0, 1, 1, 3]
