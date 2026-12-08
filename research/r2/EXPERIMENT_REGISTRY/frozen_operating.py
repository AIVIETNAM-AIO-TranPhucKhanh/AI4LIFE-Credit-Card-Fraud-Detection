"""Locked R1 score identity and fixed-FPR transfer on a subsequent development window."""

import hashlib
import os
from pathlib import Path

import pandas as pd
from metrics import RATES, cutoff, report
from r2_io import (
    FREEZE,
    HERE,
    PREREG,
    PRIVATE,
    atomic_json,
    checkpoint,
    digest,
    read,
    verify_checkpoint,
)
from threadpoolctl import threadpool_limits

from src.models.registry import Registry
from src.models.scoring import risk_scores


def main():
    prep = verify_checkpoint("R2-001-FEATURES")
    frame = pd.read_parquet(PRIVATE / "sparkov-development.parquet")
    outer = frame.iloc[prep["source"]["train_rows"] :].copy()
    t0 = outer.time.iloc[0]
    stop = t0 + pd.Timedelta(days=30)
    start = stop + pd.Timedelta(days=7)
    policy = (outer.time < stop).to_numpy()
    evaluation = (outer.time >= start).to_numpy()
    assert (
        outer.time[policy].max() + pd.Timedelta(days=7) < outer.time[evaluation].min()
    )
    cfg = read(PREREG)
    result = {
        "purpose": "operating-point transfer at unchanged frozen scores",
        "rows_by_role": {
            "policy": int(policy.sum()),
            "embargo": int((~(policy | evaluation)).sum()),
            "eval": int(evaluation.sum()),
        },
        "start_eval": str(start),
        "models": {},
    }
    scores = outer[["id", "time", "y", "amt"]].copy()
    candidates = read(FREEZE / "FROZEN_CANDIDATES.json")["candidates"]
    registry = Registry(
        FREEZE / "payload/repo/experiments/optimization-r1/release-registry"
    )
    for item in candidates:
        if item["dataset"] != "sparkov":
            continue
        version = item["model_version"]
        lock = cfg["locked_comparators"][version]
        directory = FREEZE / item["registry_path"]
        assert (
            digest(directory / "metadata.json") == lock["metadata_sha256"]
            and digest(directory / "estimator.joblib") == lock["artifact_sha256"]
        )
        m, model = registry.load("sparkov", version)
        assert m["threshold"].hex() == lock["threshold_hex"]
        s = risk_scores(model, outer[m["feature_names"]])
        sh = hashlib.sha256(s.astype("<f8").tobytes()).hexdigest()
        if sh != lock["audit_score_sha256"]:
            raise ValueError(
                f"Frozen score digest mismatch {version}: {sh}, expected {lock['audit_score_sha256']}"
            )
        thresholds = {"r1_locked": m["threshold"]}
        genuine = policy & (outer.y.to_numpy() == 0)
        for rate in RATES:
            thresholds["policy_fpr_" + str(rate)] = cutoff(s[genuine], rate)
        ev = outer[evaluation]
        result["models"][version] = {
            "full_outer_score_digest": sh,
            "full_outer": report(
                outer.y, s, outer.amt, outer.id, {"r1_locked": m["threshold"]}
            ),
            "transfer": report(ev.y, s[evaluation], ev.amt, ev.id, thresholds),
            "policy_class_counts": [
                int(genuine.sum()),
                int(policy.sum() - genuine.sum()),
            ],
        }
        scores[version] = s
    vector = PRIVATE / "frozen-outer.parquet"
    temp = vector.with_suffix(".partial")
    scores.to_parquet(temp, index=False)
    os.replace(temp, vector)
    file = HERE / "frozen-operating.json"
    atomic_json(file, result)
    checkpoint(
        "R2-002-FROZEN-TRANSFER",
        [file, vector],
        runner_sha256=digest(Path(__file__)),
        metrics_sha256=digest(Path(__file__).with_name("metrics.py")),
        models=list(result["models"]),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
