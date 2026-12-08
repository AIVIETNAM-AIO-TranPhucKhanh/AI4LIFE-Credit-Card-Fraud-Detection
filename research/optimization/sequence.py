"""Compare fixed-context sequence and pooled-history classifiers on Sparkov."""

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.optimization.common import BASE, OLD, ROOT, cut, save, source_path
from scripts.benchmark_sparkov_sequence import load_bundle
from src.evaluation.core import evaluate, select_threshold
from src.features.native import RAW_FIELDS
from src.models.research import build_candidate, fit_candidate
from src.models.scoring import risk_scores
from src.models.sparkov_sequence import SparkovGRU, sequence_features
from src.preprocessing.development import load_development


def run():
    folder = ROOT / "sequence"
    folder.mkdir(parents=True, exist_ok=False)
    tr, va, yt, yv, manifest = load_development("sparkov", source_path("sparkov"))
    raw = pd.concat(
        [tr[RAW_FIELDS["sparkov"]], va[RAW_FIELDS["sparkov"]]], ignore_index=True
    )
    X, w = sequence_features(raw, 8)
    n = len(tr)
    first = raw.groupby("cc_num")["trans_date_trans_time"].transform("min")
    first_clock = raw["trans_date_trans_time"].eq(first).to_numpy()
    np.testing.assert_array_equal(first_clock, w[:, -1] < 0)
    for col in w.T:
        live = np.flatnonzero(col >= 0)
        assert (
            raw.trans_date_trans_time.to_numpy()[col[live]]
            < raw.trans_date_trans_time.to_numpy()[live]
        ).all()
        assert (raw.cc_num.to_numpy()[col[live]] == raw.cc_num.to_numpy()[live]).all()
    empty = first_clock[n:]
    refit = cut(tr.trans_date_trans_time, 0.85)
    policy = cut(tr.trans_date_trans_time, 0.925)
    idx = np.arange(policy, len(raw))
    model, meta = load_bundle(OLD.parent / "gru-sealed01")
    report = {
        "cold_rows": int(empty.sum()),
        "cold_fraud": int(yv[empty].sum()),
        "cold_distinct_cards": va.loc[empty, "cc_num"].nunique(),
        "independent_first_clock_match": True,
        "all_predecessors_verified": True,
        "source_sha256": manifest["source_sha256"],
        "models": {},
    }

    def record(name, s):
        threshold = select_threshold(s[: n - policy], 0.005)
        report["models"][name] = evaluate(
            yv, s[n - policy :], va.amt.to_numpy(), va.trans_num.tolist(), threshold
        )
        save(folder / (name + ".json"), report["models"][name])

    for length in (0, 2, 4, 8):
        window = w.copy()
        if length < 8:
            window[:, : 8 - length] = -1
        s = model.scores(X, window, idx)
        record("gru8_context" + str(length), s)
    short = SparkovGRU(BASE, meta["selected_options"], 4)
    short.fit(X, w[:, -4:], yt, refit)
    joblib.dump(short, folder / "gru4.joblib", compress=3)
    record("gru4_refit", short.scores(X, w[:, -4:], idx))
    # Current cold predictors plus pooled earlier vectors. Both estimators may
    # see exactly the same inputs as GRU8, including prior categories.
    encoded = pd.get_dummies(X, columns=["category"], dtype=np.float32)
    # Derive the category vocabulary exclusively from the fit prefix.
    known = pd.get_dummies(X.iloc[:refit], columns=["category"]).columns
    encoded = encoded[known].to_numpy(dtype=np.float32)
    count = (w >= 0).sum(axis=1)
    pooled = np.zeros_like(encoded)
    for col in w.T:
        mask = col >= 0
        pooled[mask] += encoded[col[mask]]
    pooled /= np.maximum(count, 1)[:, None]
    frame = X.copy()
    for i in range(pooled.shape[1]):
        frame[f"past_mean_{i}"] = pooled[:, i]
    frame["past_count"] = count
    for name in ("catboost", "xgboost"):
        options = BASE["families"][name][0]
        candidate = build_candidate(
            name, frame.iloc[:refit], ["category"], yt[:refit], BASE, options
        )
        fit_candidate(name, candidate, frame.iloc[:refit], yt[:refit])
        record(name + "_same8", risk_scores(candidate, frame.iloc[idx]))
    save(folder / "summary.json", report)


if __name__ == "__main__":
    with threadpool_limits(4):
        run()
