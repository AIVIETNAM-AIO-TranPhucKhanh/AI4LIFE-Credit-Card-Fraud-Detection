"""Check saved claims against transaction evidence through a second implementation, without model fitting."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from metrics import cutoff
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


def independent_ap(y, s):
    grouped = (
        pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s)})
        .groupby("s", sort=True)
        .y.agg(["sum", "size"])
        .iloc[::-1]
    )
    precision = grouped["sum"].cumsum() / grouped["size"].cumsum()
    return float(np.dot(precision, grouped["sum"]) / grouped["sum"].sum())


def check_ap(y, s, ap):
    if not np.isclose(independent_ap(y, s), ap, rtol=0, atol=2e-13):
        raise ValueError("saved AP differs from direct tie-group integration")


def confirm_decs(y, s, d):
    pos = np.asarray(y) == 1
    flag = np.asarray(s) >= d["threshold"]
    values = [
        int(np.count_nonzero(pos & flag)),
        int(np.count_nonzero(~pos & flag)),
        int(np.count_nonzero(pos & ~flag)),
        int(np.count_nonzero(~pos & ~flag)),
    ]
    assert values == [d[x] for x in ["tp", "fp", "fn", "tn"]]


def main():
    registrations = [
        "R2-000-REGISTERED.json",
        "R2-025-STRESS-REGISTERED.json",
        "R2-040-WEAK-REGISTERED.json",
    ]
    cpfiles = [
        p
        for p in sorted(HERE.glob("R2-*.json"))
        if p.name not in registrations and p.name != "R2-099-VERIFIED.json"
    ]
    for p in cpfiles:
        verify_checkpoint(p.stem)
    for r, config, k in zip(
        registrations,
        ["R2-SPARKOV-CHRONO-01", "R2-SPARKOV-CATEGORY-02", "R2-SPARKOV-WEAK-03"],
        ["sha256", "protocol_sha256", "protocol_sha256"],
    ):
        assert read(HERE / r)[k] == digest(
            MASTER / "RESEARCH_PROTOCOLS" / (config + ".json")
        )
    rng = np.random.default_rng(501)
    for rates in [(0, 0.1, 0.25, 0.5, 0.999), (0.001, 0.005, 0.01, 0.05, 0.98)]:
        for n in [1, 7, 100, 999]:
            g = rng.integers(0, 10, size=n).astype(float)
            for r in rates:
                t = cutoff(g, r)
                count = (g >= t).sum()
                assert count <= np.floor(n * r)
                assert (g >= np.nextafter(t, -np.inf)).sum() > np.floor(n * r)
    count = 0
    decisions = 0
    ids = set()
    for f in range(1, 5):
        vec = pd.read_parquet(PRIVATE / f"fold{f}-scores.parquet")
        assert ids.isdisjoint(vec.id) and vec.id.is_unique
        ids.update(vec.id)
        result = read(HERE / f"fold{f}-results.json")
        assert (
            hashlib.sha256("\n".join(vec.id).encode()).hexdigest()
            == result["roles"]["eval"]["ordered_ids_sha256"]
        )
        for n, m in result["models"].items():
            check_ap(vec.y, vec[n], m["ap"])
            count += 1
            for d in m["policies"].values():
                confirm_decs(vec.y, vec[n], d)
                decisions += 1
        ss = pd.read_parquet(PRIVATE / f"stress{f}.parquet")
        assert vec.id.equals(ss.id) and vec.y.equals(ss.y)
        for name, item in read(HERE / f"stress{f}.json").items():
            m = item["metrics"]
            check_ap(ss.y, ss[name], m["ap"])
            count += 1
            confirm_decs(ss.y, ss[name], m["policies"]["clean_policy"])
            decisions += 1
    lock = pd.read_parquet(PRIVATE / "frozen-outer.parquet")
    frozen = read(HERE / "frozen-operating.json")
    ev = lock[lock.time >= pd.Timestamp(frozen["start_eval"])]
    for name, row in frozen["models"].items():
        assert (
            hashlib.sha256(lock[name].to_numpy(dtype="<f8").tobytes()).hexdigest()
            == row["full_outer_score_digest"]
        )
        for frame, m in [(lock, row["full_outer"]), (ev, row["transfer"])]:
            check_ap(frame.y, frame[name], m["ap"])
            count += 1
            for d in m["policies"].values():
                confirm_decs(frame.y, frame[name], d)
                decisions += 1
    weak = read(HERE / "weak-summary.json")
    for name, item in weak["trials"].items():
        vec = pd.read_parquet(PRIVATE / f"weak-{name}.parquet")
        assert ss.id.equals(vec.id)
        for mname, m in item["models"].items():
            check_ap(vec.y, vec[mname], m["ap"])
            count += 1
            confirm_decs(vec.y, vec[mname], m["at_half_percent_prior_unlabeled_policy"])
            decisions += 1
    fi = pd.read_parquet(PRIVATE / "iforest-score.parquet")
    check_ap(fi.y, fi.iforest, weak["unlabeled_iforest"]["ap"])
    count += 1
    status = {
        "status": "PASS",
        "verification_type": "second implementation same worker, no fresh independent-agent audit",
        "registered_protocols_checked": 3,
        "complete_stage_checkpoints_verified": len(cpfiles),
        "unique_main_eval_ids": len(ids),
        "ap_recomputed": count,
        "confusion_matrices_recomputed": decisions,
        "threshold_tie_boundaries_checked": 40,
        "frozen_outer_digests_checked": 2,
        "public_data_written": False,
        "ongoing_jobs": [],
    }
    out = HERE / "verification.json"
    atomic_json(out, status)
    checkpoint(
        "R2-099-VERIFIED",
        [out],
        verification_script_sha256=digest(Path(__file__)),
        **status,
    )


if __name__ == "__main__":
    main()
