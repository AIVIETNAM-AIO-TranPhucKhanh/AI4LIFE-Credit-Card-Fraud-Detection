import csv

import pytest

from src.preprocessing.sparkov import (
    LABEL_COLUMN,
    TEST_FILE,
    TIMESTAMP_COLUMN,
    TRAIN_FILE,
    prepare_sparkov,
    prepare_sparkov_cards,
)

CARD_COLUMN = "cc_num"
HEADER = ["", TIMESTAMP_COLUMN, CARD_COLUMN, "amt", LABEL_COLUMN]
TRAIN_ROWS = [
    ("0", "2020-01-01 00:00:06", "0001", "16.00", "0"),
    ("1", "2020-01-01 00:00:02", "0002", "12.00", "1"),
    ("2", "2020-01-01 00:00:04", "0003", "14.00", "0"),
    ("3", "2020-01-01 00:00:01", "0001", "11.00", "1"),
    ("4", "2020-01-01 00:00:05", "0002", "15.00", "0"),
    ("5", "2020-01-01 00:00:03", "0001", "13.00", "0"),
]
TEST_ROWS = [
    ("6", "2020-01-02 00:00:03", "0001", "13.00", "0"),
    ("7", "2020-01-02 00:00:01", "0004", "11.00", "0"),
    ("8", "2020-01-02 00:00:04", "0002", "14.00", "0"),
    ("9", "2020-01-02 00:00:02", "0001", "12.00", "1"),
]


def write_source(data_dir, train_rows=TRAIN_ROWS, test_rows=TEST_ROWS):
    raw_dir = data_dir / "raw" / "sparkov"
    raw_dir.mkdir(parents=True)
    for filename, rows in ((TRAIN_FILE, train_rows), (TEST_FILE, test_rows)):
        with (raw_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(rows)
    return raw_dir


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == HEADER
        return list(reader)


def assert_sorted(rows):
    times = [row[TIMESTAMP_COLUMN] for row in rows]
    assert times == sorted(times)


def test_row_samples_keep_counts_labels_and_time_boundary(tmp_path):
    raw_dir = write_source(tmp_path)
    _, sample_dir, train, test = prepare_sparkov(tmp_path, 3, 2, seed=42)

    for filename, count, summary in ((TRAIN_FILE, 3, train), (TEST_FILE, 2, test)):
        rows = read_rows(sample_dir / filename)
        original = read_rows(raw_dir / filename)
        assert len(rows) == summary.rows == count
        assert all(row in original for row in rows)
        assert {row[LABEL_COLUMN] for row in rows} <= {"0", "1"}
        assert summary.frauds == sum(row[LABEL_COLUMN] == "1" for row in rows)
        assert_sorted(rows)
    assert train.last_time < test.first_time


@pytest.mark.parametrize("prepare,args", [(prepare_sparkov, (3, 2)), (prepare_sparkov_cards, (2,))])
def test_same_seed_rebuilds_identical_csvs(tmp_path, prepare, args):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    write_source(first_dir)
    write_source(second_dir)
    _, first_sample, _, _ = prepare(first_dir, *args, seed=42)
    _, second_sample, _, _ = prepare(second_dir, *args, seed=42)

    for filename in (TRAIN_FILE, TEST_FILE):
        assert (first_sample / filename).read_bytes() == (second_sample / filename).read_bytes()


@pytest.mark.parametrize("prepare,args", [(prepare_sparkov, (6, 4)), (prepare_sparkov_cards, (3,))])
def test_nonbinary_labels_are_rejected(tmp_path, prepare, args):
    invalid_train = [(*TRAIN_ROWS[0][:-1], "2"), *TRAIN_ROWS[1:]]
    write_source(tmp_path, train_rows=invalid_train)

    with pytest.raises(ValueError, match="Invalid labels"):
        prepare(tmp_path, *args, seed=42)


@pytest.mark.parametrize("prepare,args", [(prepare_sparkov, (6, 4)), (prepare_sparkov_cards, (3,))])
def test_overlapping_train_and_test_are_rejected(tmp_path, prepare, args):
    index, _, *fields = TEST_ROWS[0]
    overlapping_test = [(index, TRAIN_ROWS[0][1], *fields), *TEST_ROWS[1:]]
    write_source(tmp_path, test_rows=overlapping_test)

    with pytest.raises(ValueError, match="Train/test time overlap"):
        prepare(tmp_path, *args, seed=42)


def test_card_samples_keep_all_transactions_for_the_same_cards(tmp_path):
    raw_dir = write_source(tmp_path)
    _, sample_dir, train, test = prepare_sparkov_cards(tmp_path, 2, seed=42)
    train_rows = read_rows(sample_dir / TRAIN_FILE)
    selected = {row[CARD_COLUMN] for row in train_rows}

    assert sample_dir.name == "cards-2_seed-42"
    assert len(selected) == 2
    assert selected <= {row[CARD_COLUMN] for row in read_rows(raw_dir / TRAIN_FILE)}
    for filename, summary in ((TRAIN_FILE, train), (TEST_FILE, test)):
        rows = read_rows(sample_dir / filename)
        expected = [row for row in read_rows(raw_dir / filename) if row[CARD_COLUMN] in selected]
        assert rows == sorted(expected, key=lambda row: row[TIMESTAMP_COLUMN])
        assert len(rows) == summary.rows
        assert summary.frauds == sum(row[LABEL_COLUMN] == "1" for row in rows)
    assert train.last_time < test.first_time


def test_card_sample_can_have_a_header_only_test_split(tmp_path):
    write_source(tmp_path, train_rows=[TRAIN_ROWS[0]], test_rows=[TEST_ROWS[1]])
    _, sample_dir, train, test = prepare_sparkov_cards(tmp_path, 1, seed=42)

    assert train.rows == 1
    assert test.rows == test.frauds == 0
    assert test.first_time is None and test.last_time is None
    assert read_rows(sample_dir / TEST_FILE) == []
