"""Recompute bundle rankings/workload and grouped permutation AP on development only."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.benchmark_development import PROFILES, load_cohorts
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.training.core import write_new_json


def grouped_columns(columns):
    groups = defaultdict(list)
    for column in columns:
        if column in {"Amount", "TransactionAmt", "amt", "log_amount", "amount_log"}:
            group = "amount"
        else:
            group = column.removesuffix("_missing")
        groups[group].append(column)
    return groups


def permutation(estimator, data, config):
    """Measure ranking degradation after shuffling whole native feature groups."""
    rng = np.random.default_rng(config["seed"])
    index = np.sort(
        rng.choice(len(data.valid), min(12_000, len(data.valid)), replace=False)
    )
    features = data.valid.iloc[index].reset_index(drop=True)
    labels = data.y_valid[index]
    base_ap = average_precision_score(labels, risk_scores(estimator, features))
    result = []
    for group, fields in grouped_columns(features.columns).items():
        changed = features.copy()
        drops = []
        for _ in range(3):
            shuffled = features.iloc[rng.permutation(len(features))]
            for field in fields:
                changed[field] = shuffled[field].reset_index(drop=True)
            scores = risk_scores(estimator, changed)
            drops.append(float(base_ap - average_precision_score(labels, scores)))
        result.append(
            {
                "group": group,
                "fields": fields,
                "ap_drop": float(np.mean(drops)),
                "replicates": drops,
            }
        )
    return {
        "rows": len(index),
        "fraud": int(labels.sum()),
        "sample_ap": float(base_ap),
        "groups": sorted(result, key=lambda x: -x["ap_drop"]),
    }


def audit(root, profile, source, *, explain):
    run = root / profile
    summary = json.loads((run / "comparison.json").read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    dataset, _, _ = PROFILES[profile]
    data = load_cohorts(profile, source, config)
    assert data.manifest == json.loads(
        (run / "manifest.json").read_text(encoding="utf-8")
    )
    registry = Registry(root / "registry")
    report = {}
    models = summary["models"]
    selected = set()
    if explain:
        selected.add(max(models, key=lambda k: models[k]["average_precision"]))
        if profile == "ieee-cis":
            selected.add("autoencoder")
    with threadpool_limits(config["threads"]):
        for model, row in models.items():
            meta, estimator = registry.load(dataset, row["model_version"])
            assert meta["artifact_sha256"] == row["artifact_sha256"]
            scores = risk_scores(estimator, data.valid)
            assert (
                hashlib.sha256(scores.astype("<f8").tobytes()).hexdigest()
                == row["validation_scores_sha256"]
            )
            assert (
                average_precision_score(data.y_valid, scores)
                == row["average_precision"]
            )
            assert roc_auc_score(data.y_valid, scores) == row["roc_auc"]
            label = data.y_valid.astype(bool)
            alerts = scores >= meta["threshold"]
            assert int((alerts & ~label).sum()) == row["fp"]
            assert int((alerts & label).sum()) == row["tp"]
            assert int(alerts.sum()) == row["n_alerts"]
            ranking = pd.DataFrame(
                {
                    "score": scores,
                    "id": data.ids,
                    "label": label,
                    "amount": np.abs(data.amounts),
                }
            ).sort_values(["score", "id"], ascending=[False, True])
            for factor, divisor in (("0.005", 200), ("0.01", 100)):
                expected = row["budgets"][factor]
                top = ranking.iloc[: len(ranking) // divisor]
                hits = top.loc[top["label"]]
                assert len(hits) == expected["tp"] and len(top) == expected["k"]
                np.testing.assert_allclose(len(hits) / label.sum(), expected["recall"])
                np.testing.assert_allclose(len(hits) / len(top), expected["precision"])
                np.testing.assert_allclose(
                    hits["amount"].sum()
                    / ranking.loc[ranking["label"], "amount"].sum(),
                    expected["fraud_amount_recall"],
                )
            calibration = risk_scores(estimator, data.train.iloc[data.refit_stop :])
            assert (
                int((calibration >= meta["threshold"]).sum())
                == row["calibration_alerts"]
            )
            assert row["calibration_alerts"] <= len(calibration) // 200
            assert (
                max(row["trials"], key=lambda t: (t["inner_ap"], -t["trial"]))["trial"]
                == row["selected_trial"]
            )
            report[model] = {"digest": meta["artifact_sha256"], "metric_replay": "pass"}
            if model in selected:
                report[model]["permutation"] = permutation(estimator, data, config)
            print(f"{profile}/{model}: replay verified", flush=True)
    return report


def export_metrics(root, destination):
    fields = (
        "average_precision",
        "roc_auc",
        "rows",
        "fraud_cases",
        "threshold",
        "n_alerts",
        "tp",
        "fp",
        "fpr",
        "recall",
        "precision",
        "fixed_fraud_amount_recall",
        "fit_seconds",
        "fit_cpu_seconds",
        "peak_worker_mib",
    )
    lines = []
    for profile in PROFILES:
        summary = json.loads(
            (root / profile / "comparison.json").read_text(encoding="utf-8")
        )
        for key in ("models", "frozen_v011"):
            for model, result in summary[key].items():
                row = {"profile": profile, "source": key, "model": model}
                row.update({f: result.get(f) for f in fields})
                for budget, short in (("0.005", "0.5%"), ("0.01", "1%")):
                    row.update(
                        {
                            f"{k}@{short}": v
                            for k, v in result["budgets"][budget].items()
                        }
                    )
                for label, block in result.get("estimator_latency", {}).items():
                    for perc in ("p50_ms", "p95_ms"):
                        row[f"estimator_{label}_{perc}"] = block[perc]
                for perc in ("p50_ms", "p95_ms"):
                    row[f"api_{perc}"] = result.get("api_latency", {}).get(perc)
                lines.append(row)
    columns = list(dict.fromkeys(key for line in lines for key in line))
    with destination.open("x", newline="", encoding="utf-8") as handle:
        csvout = csv.DictWriter(handle, fieldnames=columns)
        csvout.writeheader()
        csvout.writerows(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_subparsers(dest="mode", required=True)
    replay = mode.add_parser("audit")
    replay.add_argument("--profile", choices=PROFILES, required=True)
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--explain", action="store_true")
    export = mode.add_parser("export")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "audit":
        write_new_json(
            args.output,
            audit(args.root, args.profile, args.source, explain=args.explain),
        )
    else:
        export_metrics(args.root, args.output)


if __name__ == "__main__":
    main()
