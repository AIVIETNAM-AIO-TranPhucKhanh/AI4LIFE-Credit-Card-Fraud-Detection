"""Replay frozen CatBoost settings with the new refit boundary."""

import json
from time import perf_counter

import joblib
from threadpoolctl import threadpool_limits

from research.optimization.common import (
    OLD,
    PROFILES,
    REPO_ROOT,
    ROOT,
    cohorts,
    cut,
    save,
    source_path,
)
from src.evaluation.core import evaluate, select_threshold
from src.features.native import CATEGORICAL
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development
from src.training.core import make_model


def run(profile):

    cfg = json.loads(
        (REPO_ROOT / "config/core-models.json").read_text(encoding="utf-8")
    )
    ds, _, clock = PROFILES[profile]
    d = cohorts(profile)
    b = d.refit_stop
    raw, *_ = load_development(ds, source_path(ds))
    c = cut(raw[clock], 0.925)
    model = make_model("catboost", list(d.train), CATEGORICAL[ds], cfg)
    start = perf_counter()
    model.fit(d.train.iloc[:b], d.y_train[:b])
    elapsed = perf_counter() - start
    s = risk_scores(model, d.valid)
    t = select_threshold(risk_scores(model, d.train.iloc[c:]), 0.005)
    out = evaluate(d.y_valid, s, d.amounts, d.ids, t)
    folder = ROOT / "controls" / profile
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, folder / "catboost.joblib", compress=3)
    out.update(
        fit_seconds=elapsed,
        config=cfg["catboost"],
        parent_frozen_ap=json.loads(
            (OLD / profile / "frozen-replay.json").read_text(encoding="utf-8")
        )["catboost"]["average_precision"],
    )
    save(folder / "catboost.json", out)


if __name__ == "__main__":
    import sys

    with threadpool_limits(4):
        run(sys.argv[1])
