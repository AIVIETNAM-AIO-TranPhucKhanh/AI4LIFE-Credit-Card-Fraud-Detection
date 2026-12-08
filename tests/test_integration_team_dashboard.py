"""Proposed #17 acceptance tests over the actual #12 producer and Core reader."""

import hashlib
import json

import pandas as pd

from dashboard.services.data_service import dataset_catalog, open_local
from src.preprocessing.team_catalog import TEAM_PROTOCOLS, TeamDevelopmentCatalog
from src.preprocessing.training_data import write_training_splits


def test_manifest_written_by_pr12_is_consumed_by_pr17(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "ulb" / "creditcard.csv"
    raw.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "Time": [0, 5000, 64800, 65000, 86400, 90000],
            "Amount": [2, 20, 7, 70, 5, 50],
            "Class": [0, 1, 0, 1, 0, 1],
            "V1": [-1, -2, -3, 1, 2, 3],
        }
    ).to_csv(raw, index=False)
    folder = write_training_splits("ulb", tmp_path)
    manifest = folder / "manifest.json"
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    # The consumer must work when the synthetic reserved file is entirely absent.
    (folder / "test.csv").unlink()
    protocol = TEAM_PROTOCOLS["ulb"]
    catalog = TeamDevelopmentCatalog(manifest, pin, "ulb", protocol=protocol)
    train, validation = catalog.read_pair()
    assert train["time_seconds"].tolist() == [0, 5000]
    assert validation["time_seconds"].tolist() == [64800, 65000]
    prefix = hashlib.sha256(raw.read_bytes()).hexdigest()[:20]
    assert validation["transaction_id"].tolist() == [
        f"ulb-{prefix}-2",
        f"ulb-{prefix}-3",
    ]
    monkeypatch.setenv(
        "AI4LIFE_DEVELOPMENT_CATALOGS",
        json.dumps(
            [
                {
                    "manifest": str(manifest),
                    "sha256": pin,
                    "dataset": "ulb",
                    "protocol": protocol,
                }
            ]
        ),
    )
    sources = dataset_catalog(tmp_path)
    assert len(sources) == 2
    source = next(item for item in sources.values() if item.split == "val")
    assert open_local("Validation", source).frame.equals(validation)
