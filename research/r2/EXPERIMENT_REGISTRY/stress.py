"""Evaluate a category transport outage and train-time dropout mitigation."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark import SEED, STARTS, TEMPORAL, configure_tree, get_roles
from metrics import cutoff, report
from r2_io import (
    HERE,
    MASTER,
    PRIVATE,
    atomic_json,
    checkpoint,
    digest,
    read,
    verify_checkpoint,
)
from sklearn.linear_model import LogisticRegression
from summarize import paired_boot
from threadpoolctl import threadpool_limits

from src.models.calibration import log_odds

STRESS = MASTER / "RESEARCH_PROTOCOLS/R2-SPARKOV-CATEGORY-02.json"
SENTINEL = "__R2_TRANSPORT_MISSING__"


def mask(frame, which, start=None):
    if which == "clean":
        return frame
    f = frame.copy()
    if which == "10pct_id_mask":
        lost = f.id.str[:8].map(lambda s: int(s, 16) % 10 == 0)
    elif which == "outage36h":
        lost = f.time >= start + pd.Timedelta(days=7) - pd.Timedelta(hours=36)
    elif which == "100pct_mask":
        lost = np.ones(len(f), dtype=bool)
    else:
        raise ValueError(which)
    assert SENTINEL not in f.category.unique()
    f.loc[lost, "category"] = SENTINEL
    f.loc[lost, "is_online"] = 0
    return f


def main():
    assert read(HERE / "R2-025-STRESS-REGISTERED.json")["protocol_sha256"] == digest(
        STRESS
    )
    verify_checkpoint("R2-001-FEATURES")
    frame = pd.read_parquet(PRIVATE / "sparkov-development.parquet")
    results = []
    frames = []
    for i, t in enumerate(STARTS, 1):
        mark = f"R2-03{i}-STRESS"
        data_file = HERE / f"stress{i}.json"
        vec_file = PRIVATE / f"stress{i}.parquet"
        if (HERE / (mark + ".json")).exists():
            cp = verify_checkpoint(mark)
            assert cp["stress_protocol_sha256"] == digest(STRESS) and cp[
                "runner_sha256"
            ] == digest(Path(__file__))
            results.append(read(data_file))
            frames.append(pd.read_parquet(vec_file))
            continue
        started = time.perf_counter()
        roles, _ = get_roles(frame, t)
        vectors = roles["eval"][["id", "time", "y"]].copy()
        result = {}
        for method, train_scheme in [
            ("baseline", "clean"),
            ("dropout", "10pct_id_mask"),
        ]:
            train = mask(roles["train"], train_scheme)
            op = configure_tree(train, TEMPORAL, 15)
            cal = LogisticRegression(C=1, max_iter=400, random_state=SEED).fit(
                log_odds(op(roles["calibration"])), roles["calibration"].y
            )

            def pred(x, cal=cal, op=op):
                return cal.predict_proba(log_odds(op(x)))[:, 1]

            o = roles["policy"]
            threshold = cutoff(pred(o)[o.y.to_numpy() == 0], 0.001)
            for scenario in ["clean", "10pct_id_mask", "outage36h", "100pct_mask"]:
                ev = mask(roles["eval"], scenario, t)
                scores = pred(ev)
                key = method + "." + scenario
                vectors[key] = scores
                result[key] = {
                    "masked_rows": int((ev.category == SENTINEL).sum()),
                    "metrics": report(
                        ev.y, scores, ev.amt, ev.id, {"clean_policy": threshold}
                    ),
                }
        reference = read(HERE / f"fold{i}-results.json")["models"][
            "lgbm.fixed15.temporal"
        ]
        assert abs(result["baseline.clean"]["metrics"]["ap"] - reference["ap"]) < 1e-12
        ftmp = vec_file.with_suffix(".partial")
        vectors.to_parquet(ftmp, index=False)
        os.replace(ftmp, vec_file)
        atomic_json(data_file, result)
        checkpoint(
            mark,
            [vec_file, data_file],
            stress_protocol_sha256=digest(STRESS),
            runner_sha256=digest(Path(__file__)),
            fold=i,
            wall_seconds=time.perf_counter() - started,
        )
        frames.append(vectors)
        results.append(result)
    effects = {}
    for scenario in ["clean", "10pct_id_mask", "outage36h", "100pct_mask"]:
        a = "dropout." + scenario
        b = "baseline." + scenario
        effects[scenario] = {
            "baseline_mean_fold_ap": float(
                np.mean([r[b]["metrics"]["ap"] for r in results])
            ),
            "dropout_mean_fold_ap": float(
                np.mean([r[a]["metrics"]["ap"] for r in results])
            ),
            "interval_by_block_days": {
                str(d): paired_boot(frames, a, b, d) for d in [1, 2]
            },
        }
    out = HERE / "stress-summary.json"
    atomic_json(out, effects)
    checkpoint(
        "R2-039-STRESS-ANALYSIS",
        [out],
        stress_protocol_sha256=digest(STRESS),
        runner_sha256=digest(Path(__file__)),
        label="synthetic corruption on published Sparkov simulator benchmark",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
