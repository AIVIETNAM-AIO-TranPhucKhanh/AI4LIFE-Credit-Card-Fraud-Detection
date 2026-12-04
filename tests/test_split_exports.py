import json

import pandas as pd
import pytest

from config import ml_checks as settings
from src.pipeline.model_delivery import load_project_data
from src.preprocessing.split_exports import read_split_export


@pytest.fixture
def split_export(tmp_path):
    directory = tmp_path / "ulb-export"
    directory.mkdir()
    splits = {}
    for name, start in [("train", 0), ("val", 2), ("test", 4)]:
        frame = pd.DataFrame(
            {
                "time_seconds": [start, start + 1],
                "amount": [3.0, 10.0],
                "is_fraud": [0, 1],
            }
        )
        frame.to_csv(directory / f"{name}.csv", index=False)
        splits[name] = {
            "rows": 2,
            "frauds": 1,
            "fraud_rate": 0.5,
            "first_time_seconds": float(start),
            "last_time_seconds": float(start + 1),
        }
    manifest = {
        "dataset": "ulb",
        "cutoffs_seconds": {"val": 2.0, "test": 4.0},
        "splits": splits,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_split_export_rejects_equal_times_across_sets(split_export):
    path = split_export / "val.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "time_seconds"] = 1
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="time overlap"):
        read_split_export(split_export)


def test_split_export_detects_manifest_disagreement(split_export):
    path = split_export / "test.csv"
    frame = pd.read_csv(path)
    frame["is_fraud"] = 0
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="manifest"):
        read_split_export(split_export)


def test_release_accepts_pr12_exports_and_multiple_parquet_shards(
    split_export, monkeypatch
):
    root = split_export.parent
    shards = root / "cardhistory-shards"
    shards.mkdir()
    frame = pd.read_csv(split_export / "train.csv")
    frame.iloc[:1].to_parquet(shards / "part-00.parquet", index=False)
    frame.iloc[1:].to_parquet(shards / "part-01.parquet", index=False)
    inputs = {"ulb": split_export.name, "cardhistory-fraud": shards.name}
    monkeypatch.setattr(settings, "PROJECT_INPUTS", inputs)
    monkeypatch.setattr(
        settings, "SOURCE_TIMESTAMPS", dict.fromkeys(inputs, "fixture seconds")
    )
    monkeypatch.setattr(settings, "PROJECT_WINDOWS", dict.fromkeys(inputs, (2, 4, 6)))
    monkeypatch.setattr(
        settings, "PROJECT_LABEL_DELAY_SECONDS", dict.fromkeys(inputs, 0)
    )
    monkeypatch.setattr(settings, "UNKNOWN_LABEL_POLICY", "reject")
    monkeypatch.setattr(settings, "PROJECT_POLICY", settings.DEMO_POLICY)

    data, hashes = load_project_data(root)

    assert data["ulb"]["time_seconds"].tolist() == list(range(6))
    assert data["cardhistory-fraud"]["time_seconds"].tolist() == [0, 1]
    assert set(hashes["cardhistory-fraud"]) == {
        "cardhistory-shards/part-00.parquet",
        "cardhistory-shards/part-01.parquet",
    }
    assert f"{split_export.name}/manifest.json" in hashes["ulb"]
    monkeypatch.setattr(
        settings, "PROJECT_WINDOWS", {"ulb": (1, 4, 6), "cardhistory-fraud": (2, 4, 6)}
    )
    with pytest.raises(ValueError, match="preserve the exported split cutoffs"):
        load_project_data(root)
