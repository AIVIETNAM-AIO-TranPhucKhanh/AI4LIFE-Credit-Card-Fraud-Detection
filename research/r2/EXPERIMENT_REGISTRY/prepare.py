"""Materialize a private Sparkov development feature cache from the verified official train only."""

import os
from pathlib import Path

import pandas as pd
from r2_io import HERE, PREREG, PRIVATE, checkpoint, digest, read, required_path

from src.features.native import FeatureSession
from src.preprocessing.development import load_development


def main():
    registration = read(HERE / "R2-000-REGISTERED.json")
    assert registration["sha256"] == digest(PREREG)
    cfg = read(PREREG)["source"]
    path = required_path("AI4LIFE_R2_SPARKOV_TRAIN", kind="file")
    assert (
        path.is_file() and not path.is_symlink() and path.stat().st_size == cfg["bytes"]
    )
    a, b, ya, yb, metadata = load_development("sparkov", path)
    assert metadata["source_sha256"] == cfg["sha256"]
    assert [len(a), len(b), int(ya.sum()), int(yb.sum())] == [
        1071686,
        224989,
        6257,
        1249,
    ]
    sess = FeatureSession("sparkov", sparkov_history=True)
    chunks = []
    for source, labels in [(a, ya), (b, yb)]:
        for start in range(0, len(source), 25000):
            raw = source.iloc[start : start + 25000]
            block = sess.transform(raw).reset_index(drop=True)
            block["id"] = raw["trans_num"].astype(str).to_numpy()
            block["time"] = pd.to_datetime(raw["trans_date_trans_time"]).to_numpy()
            block["y"] = labels[start : start + len(raw)]
            chunks.append(block)
    features = pd.concat(chunks, ignore_index=True)
    assert features.time.is_monotonic_increasing and features.id.is_unique
    assert features.time.iloc[len(a)].isoformat() == "2020-03-21T12:14:41"
    cache = PRIVATE / "sparkov-development.parquet"
    stage = cache.with_suffix(".partial")
    features.to_parquet(stage, index=False)
    os.replace(stage, cache)
    checkpoint(
        "R2-001-FEATURES",
        [cache],
        source=metadata,
        feature_code_digest=digest(
            Path(
                __import__("src.features.native", fromlist=["FeatureSession"]).__file__
            )
        ),
        source_loader_digest=digest(
            Path(
                __import__(
                    "src.preprocessing.development", fromlist=["load_development"]
                ).__file__
            )
        ),
        pipeline_digest=digest(Path(__file__)),
        columns=list(features),
        rows=len(features),
        first_time=str(features.time.iat[0]),
        last_time=str(features.time.iat[-1]),
    )
    print("verified feature cache", len(features), flush=True)


if __name__ == "__main__":
    main()
