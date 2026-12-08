"""Verify the 24 immutable trial records and compute stratified paired day-block intervals."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXPERIMENT_REGISTRY"))
from stage_paths import workdir

root = workdir() / "IEEE_PILOT"
P = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
records = {}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for start in P["folds"]["eval_start_days"]:
    for model in P["models"]:
        for group in P["groups"]:
            tag = "native" if group.startswith("native-v1") else "derived"
            key = f"day{start}-{tag}-{model}"
            record = json.loads(
                (root / "trials" / (key + ".json")).read_text(encoding="utf-8")
            )
            p = root / "private" / (key + ".npz")
            assert record["hashes"]["protocol"] == sha(
                root / "protocol.json"
            ) and record["score_file_sha256"] == sha(p)
            with np.load(p, allow_pickle=False) as v:
                data = {k: v[k] for k in v.files}
            np.testing.assert_allclose(
                average_precision_score(data["y"], data["score"]),
                record["metrics"]["ap"],
            )
            records[(start, model, tag)] = (record, data)
out = {
    "protocol": P["id"],
    "preregistered_protocol_sha256": sha(root / "protocol.json"),
    "fits": len(records),
    "conditional_interval": "paired calendar days sampled with replacement within each of four fixed folds",
    "models": {},
}
for model in P["models"]:
    rng = np.random.default_rng(841)
    intervals = []
    folds = []
    seen = set()
    for start in P["folds"]["eval_start_days"]:
        a, base = records[start, model, "native"]
        b, alt = records[start, model, "derived"]
        for k in ["y", "id", "clock"]:
            np.testing.assert_array_equal(base[k], alt[k])
        assert a["roles"] == b["roles"] and not seen.intersection(base["id"])
        seen.update(base["id"])
        days = base["clock"] // 86400 - start
        assert set(days) == set(range(7))
        estimates = []
        for draw in range(400):
            day_weights = np.bincount(rng.integers(0, 7, size=7), minlength=7)
            weight = day_weights[days]
            if np.unique(base["y"][weight > 0]).size != 2:
                raise ValueError("Class support")
            scores = [
                average_precision_score(base["y"], d["score"], sample_weight=weight)
                for d in (base, alt)
            ]
            estimates.append(scores[1] - scores[0])
        intervals.append(estimates)

        def compact(row):
            m = row["metrics"]
            return {
                "ap": m["ap"],
                "roc_auc": m["roc_auc"],
                "pr_auc_trapezoidal": m["pr_auc_trapezoidal"],
                "brier": m["brier"],
                "recall": m["policies"]["0.01"]["recall"],
                "fpr": m["policies"]["0.01"]["fpr"],
                "seconds": row["seconds"],
                "warnings": row["warnings"],
            }

        folds.append(
            {
                "start_day": start,
                "rows": len(days),
                "fraud": int(base["y"].sum()),
                "native": compact(a),
                "derived": compact(b),
            }
        )
    means = {
        tag: {
            k: float(np.mean([f[tag][k] for f in folds]))
            for k in ("ap", "roc_auc", "brier", "recall", "fpr")
        }
        for tag in ("native", "derived")
    }
    d = means["derived"]["ap"] - means["native"]["ap"]
    ci = np.quantile(np.mean(intervals, axis=0), [0.025, 0.975]).tolist()
    pos = sum(f["derived"]["ap"] > f["native"]["ap"] for f in folds)
    gate = (
        d >= 0.01
        and ci[0] > 0
        and pos >= 3
        and means["derived"]["recall"] >= means["native"]["recall"]
        and means["derived"]["fpr"] <= 0.0125
    )
    out["models"][model] = {
        "folds": folds,
        "means": means,
        "delta_ap": d,
        "conditional_ci95": ci,
        "positive_folds": pos,
        "passes_rule": bool(gate) if model == "CatBoost" else None,
    }
out["advance"] = out["models"]["CatBoost"]["passes_rule"]
out["trial_manifest"] = {f.name: sha(f) for f in (root / "trials").glob("*.json")}
payload = json.dumps(out, indent=2) + "\n"
temp = root / "summary.tmp"
temp.write_text(payload, encoding="utf-8")
temp.replace(root / "summary.json")
for model, s in out["models"].items():
    print(
        model,
        s["means"],
        s["delta_ap"],
        s["conditional_ci95"],
        s["positive_folds"],
        s["passes_rule"],
    )
