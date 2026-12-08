"""Recompute effects from private aligned score vectors with stratified temporal block resampling."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from metrics import report
from r2_io import (
    HERE,
    PREREG,
    PRIVATE,
    atomic_json,
    checkpoint,
    digest,
    read,
    verify_checkpoint,
)
from sklearn.metrics import average_precision_score, roc_auc_score


def weighted_ap_kernel(y, score, block):
    order = np.argsort(-score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    labels = y[order]
    group = block[order]

    def apply(block_weights):
        w = block_weights[group]
        tp = np.add.reduceat(w * labels, starts)
        tot = np.add.reduceat(w, starts)
        cum_tp = np.cumsum(tp)
        cum_tot = np.cumsum(tot)
        keep = tp > 0
        if not cum_tp[-1]:
            return np.nan
        return float(np.dot(tp[keep], cum_tp[keep] / cum_tot[keep]) / cum_tp[-1])

    return apply


def paired_boot(frames, a, b, days):
    rng = np.random.default_rng(23127)
    estimates = []
    blocks = []
    for f in frames:
        day = (
            f.time.dt.normalize() - f.time.dt.normalize().min()
        ).dt.days.to_numpy() // days
        n = int(day.max()) + 1
        ks = [weighted_ap_kernel(f.y.to_numpy(), f[m].to_numpy(), day) for m in [a, b]]
        reference = average_precision_score(f.y, f[a]) - average_precision_score(
            f.y, f[b]
        )
        assert abs(ks[0](np.ones(n)) - ks[1](np.ones(n)) - reference) < 1e-10
        estimates.append(reference)
        blocks.append((n, ks))
    draws = []
    for _ in range(300):
        diffs = []
        for n, ks in blocks:
            weights = rng.multinomial(n, np.full(n, 1 / n))
            diffs.append(ks[0](weights) - ks[1](weights))
        if np.isfinite(diffs).all():
            draws.append(np.mean(diffs))
    if len(draws) < 285:
        raise ValueError("excess single-class draws")
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "fold_differences": [float(x) for x in estimates],
        "mean_fold_ap_difference": float(np.mean(estimates)),
        "interval_95_percentile": [float(lo), float(hi)],
        "draws_used": len(draws),
        "block_days": days,
    }


def main():
    verify_checkpoint("R2-002-FROZEN-TRANSFER")
    frozen = pd.read_parquet(PRIVATE / "frozen-outer.parquet")
    records = []
    frames = []
    for i in range(1, 5):
        verify_checkpoint(f"R2-01{i}-FOLD")
        f = pd.read_parquet(PRIVATE / f"fold{i}-scores.parquet")
        result = read(HERE / f"fold{i}-results.json")
        outer = f.merge(
            frozen, on=["id", "time", "y", "amt"], how="left", validate="one_to_one"
        )
        assert not outer.isna().any().any() and f.id.equals(outer.id)
        assert (
            hashlib.sha256("\n".join(f.id).encode()).hexdigest()
            == result["roles"]["eval"]["ordered_ids_sha256"]
        )
        for name, m in result["models"].items():
            assert abs(average_precision_score(f.y, f[name]) - m["ap"]) < 1e-13
        for name, m in read(PREREG)["locked_comparators"].items():
            result["models"][name] = report(
                outer.y,
                outer[name],
                outer.amt,
                outer.id,
                {"r1_locked": float.fromhex(m["threshold_hex"])},
            )
        records.append(result)
        frames.append(outer)
    pooled = pd.concat(frames, ignore_index=True)
    assert pooled.id.is_unique and pooled.time.is_monotonic_increasing
    models = {}
    for name in records[0]["models"]:
        rows = [r["models"][name] for r in records]
        deltas = [
            r["policies"]["r1_locked" if name.startswith("opt-r1-") else "0.001"]
            for r in rows
        ]
        count = {k: sum(row[k] for row in deltas) for k in ["tp", "fp", "fn", "tn"]}
        models[name] = {
            "ap_by_fold": [r["ap"] for r in rows],
            "mean_fold_ap": float(np.mean([r["ap"] for r in rows])),
            "pooled_ap": float(average_precision_score(pooled.y, pooled[name])),
            "pooled_auc": float(roc_auc_score(pooled.y, pooled[name])),
            "policy_type": "frozen R1 original"
            if name.startswith("opt-r1-")
            else "prior negative FPR 0.001",
            "policy_summed": count,
            "fold_policy": deltas,
        }
    comparisons = {
        "H1_behavioral_minus_temporal_fixed15": [
            "lgbm.fixed15.behavioral",
            "lgbm.fixed15.temporal",
        ],
        "H2_tuned_minus_fixed15_temporal": [
            "lgbm.tuned.temporal",
            "lgbm.fixed15.temporal",
        ],
    }
    effects = {
        k: {str(d): paired_boot(frames, *names, d) for d in [1, 2]}
        for k, names in comparisons.items()
    }
    x = HERE / "matched-summary.json"
    atomic_json(
        x,
        {
            "folds": 4,
            "rows": len(pooled),
            "fraud": int(pooled.y.sum()),
            "models": models,
            "paired_effects": effects,
            "frozen_fold_metrics": {
                str(r["fold"]): {
                    n: m for n, m in r["models"].items() if n.startswith("opt-r1-")
                }
                for r in records
            },
            "classes_by_role": [
                {k: [v["rows"], v["fraud"]] for k, v in r["roles"].items()}
                for r in records
            ],
            "tuning": {str(r["fold"]): r["tuning"] for r in records},
            "resource": {
                "folds_seconds": [r["whole_fold_wall_seconds"] for r in records],
                "peak_process_rss_bytes": max(
                    r["process_peak_rss_bytes_macos"] for r in records
                ),
            },
        },
    )
    checkpoint(
        "R2-020-MATCHED-ANALYSIS",
        [x],
        runner_sha256=digest(Path(__file__)),
        draws=300,
        seed=23127,
    )


if __name__ == "__main__":
    main()
