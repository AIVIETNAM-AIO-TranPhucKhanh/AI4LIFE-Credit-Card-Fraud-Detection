"""Paired moving-block bootstrap of development AP with arbitrary block starts."""

import json

import numpy as np
from sklearn.metrics import average_precision_score

from research.optimization.common import (
    BASELINE_REGISTRY,
    OLD,
    PROFILES,
    ROOT,
    cohorts,
    save,
)
from src.models.registry import Registry
from src.models.scoring import risk_scores


def block_weights(n, length, rng):
    if not 0 < length <= n:
        raise ValueError("Invalid block length")
    k = (n + length - 1) // length
    sizes = np.full(k, length)
    sizes[-1] = n - length * (k - 1)
    starts = rng.integers(0, n - length + 1, size=k)
    delta = np.bincount(starts, minlength=n + 1) - np.bincount(
        starts + sizes, minlength=n + 1
    )
    return delta.cumsum()[:-1]


def run():
    profile = "sparkov-cold"
    ds, feature, _ = PROFILES[profile]
    d = cohorts(profile)
    r = Registry(OLD / "registry")
    version = json.loads(
        (OLD / profile / "comparison.json").read_text(encoding="utf-8")
    )["models"]["mlp"]["model_version"]
    scores = risk_scores(r.load(ds, version)[1], d.valid)
    r = Registry(BASELINE_REGISTRY)
    v = next(
        m["model_version"]
        for m in r.list_models()
        if m["feature_profile"] == feature and m["model_name"] == "catboost"
    )
    ref = risk_scores(r.load(ds, v)[1], d.valid)
    obs = average_precision_score(d.y_valid, scores) - average_precision_score(
        d.y_valid, ref
    )
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(200):
        w = block_weights(len(scores), 4096, rng)
        assert w.min() >= 0 and w.sum() == len(scores)
        differences.append(
            average_precision_score(d.y_valid, scores, sample_weight=w)
            - average_precision_score(d.y_valid, ref, sample_weight=w)
        )
    save(
        ROOT / "decisions" / profile / "moving-bootstrap.json",
        {
            "method": "paired noncircular overlapping moving blocks; final sampled block truncated to preserve sample size",
            "rows": len(scores),
            "block_rows": 4096,
            "draws": 200,
            "seed": 42,
            "ap_difference": obs,
            "interval": np.percentile(differences, [2.5, 97.5]).tolist(),
        },
    )


if __name__ == "__main__":
    run()
