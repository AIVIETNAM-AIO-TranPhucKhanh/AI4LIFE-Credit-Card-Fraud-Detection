"""Matched eight-event memory-cell comparison on the same development population."""

from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from research.optimization.common import BASE, ROOT, cut, save, source_path
from src.evaluation.core import evaluate, select_threshold
from src.features.native import RAW_FIELDS
from src.models.masked_lstm import SparkovLSTM
from src.models.sparkov_sequence import sequence_features
from src.preprocessing.development import load_development


def run():
    folder = ROOT / "lstm"
    folder.mkdir(parents=True, exist_ok=False)
    tr, va, yt, yv, _ = load_development("sparkov", source_path("sparkov"))
    raw = pd.concat(
        [tr[RAW_FIELDS["sparkov"]], va[RAW_FIELDS["sparkov"]]], ignore_index=True
    )
    X, w = sequence_features(raw, 8)
    model = SparkovLSTM(BASE, {"width": 24, "epochs": 3}, 8)
    start = perf_counter()
    model.fit(X, w, yt, cut(tr.trans_date_trans_time, 0.85))
    elapsed = perf_counter() - start
    c = cut(tr.trans_date_trans_time, 0.925)
    scores = model.scores(X, w, np.arange(c, len(raw)))
    k = len(tr) - c
    t = select_threshold(scores[:k], 0.005)
    out = evaluate(yv, scores[k:], va.amt.to_numpy(), va.trans_num.tolist(), t)
    path = folder / "estimator.joblib"
    joblib.dump(model, path, compress=3)
    row = len(raw) - 1
    past = w[row][w[row] >= 0]
    assert np.isclose(
        joblib.load(path).score_request(raw.iloc[[*past, row]]), scores[-1], atol=1e-6
    )
    save(
        folder / "summary.json",
        {**out, "fit_seconds": elapsed, "artifact_bytes": path.stat().st_size},
    )


if __name__ == "__main__":
    run()
