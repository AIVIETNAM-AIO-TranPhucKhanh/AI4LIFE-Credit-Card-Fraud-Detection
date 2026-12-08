import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from scripts.benchmark_development import cut_indices
from src.models.research import GenuineAutoencoder, bounded_preprocessor
from src.models.scoring import risk_scores
from src.models.sparkov_sequence import SparkovGRU, past_indices, sequence_features

CONFIG = json.loads(
    (Path(__file__).parents[1] / "config/finalization.json").read_text(encoding="utf-8")
)


def test_inner_cuts_reserve_whole_clock_groups():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 7, 8, 9])
    a, b = cut_indices(values, CONFIG)
    assert (a, b) == (6, 8)
    assert values[a - 1] < values[a] < values[b]
    with pytest.raises(ValueError, match="disjoint"):
        cut_indices(np.ones(10), CONFIG)


def test_bounded_categorical_schema_on_unseen_ieee_like_categories():
    features = pd.DataFrame(
        {
            "amount": np.arange(256),
            "card1": [f"code:{i}" for i in range(256)],
            "product": ["A", "B", "C", "missing"] * 64,
        }
    )
    enc = bounded_preprocessor(
        features.columns, ["card1", "product"], CONFIG, scale=True
    )
    fitted = enc.fit_transform(features)
    sample = pd.DataFrame(
        {"amount": [1, 2], "card1": ["new", "code:5"], "product": ["B", "missing"]}
    )
    predicted = enc.transform(sample)
    assert issparse(fitted)
    assert predicted.shape == (2, 6)
    assert np.isfinite(predicted.data).all()
    assert np.array_equal(predicted.toarray()[:, 1], [1, 1])


def test_autoencoder_reference_and_portable_scores(tmp_path):
    pytest.importorskip("torch")
    import joblib

    X = pd.DataFrame(
        {"amount": [0.0, 2.0, 4.0, 20000.0], "category": ["A", "B", "B", "fraud-only"]}
    )
    labels = np.array([0, 0, 0, 1])
    config = {**CONFIG, "min_category_frequency": 1}
    encoder = bounded_preprocessor(
        X.columns, ["category"], config, scale=True, clip=True
    )
    model = GenuineAutoencoder(
        encoder, {"width": 4, "bottleneck": 2, "epochs": 2}, 42, 1
    )
    model.fit(X, labels)
    assert model.reference_rows_ == 3
    numeric = model.preprocessing.named_transformers_["numeric"]
    assert numeric.named_steps["scale"].mean_[0] == 2.0
    assert model.preprocessing.named_transformers_["category"].categories_[
        0
    ].tolist() == ["A", "B"]
    path = tmp_path / "estimator.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(
        risk_scores(model, X), risk_scores(joblib.load(path), X)
    )


def test_sequence_excludes_simultaneous_and_other_cards():
    clocks = np.array([1, 1, 2, 2, 3, 4])
    cards = np.array(["a", "a", "b", "a", "a", "b"])
    ids = np.array(["2", "1", "3", "4", "5", "6"])
    expected = [[-1, -1], [-1, -1], [-1, -1], [1, 0], [0, 3], [-1, 2]]
    actual = past_indices(clocks, cards, ids, 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        past_indices(clocks[:5], cards[:5], ids[:5], 2), actual[:5]
    )
    with pytest.raises(ValueError, match="chronological"):
        past_indices(clocks[::-1], cards, ids, 2)


def test_gru_cold_serving_and_strict_history():
    pytest.importorskip("torch")
    raw = pd.DataFrame(
        {
            "trans_num": ["x", "y", "z", "q"],
            "cc_num": ["a", "a", "b", "a"],
            "merchant": ["m"] * 4,
            "category": ["c"] * 4,
            "amt": [2.0, 3.0, 5.0, 8.0],
            "trans_date_trans_time": [f"2020-01-01 00:00:0{i}" for i in range(4)],
        }
    )
    features, windows = sequence_features(raw, 2)
    model = SparkovGRU({**CONFIG, "threads": 1}, {"epochs": 1, "width": 3}, 2)
    model.fit(features, windows, np.array([0, 1, 0]), stop=3)
    cold = model.score_request(raw.iloc[[-1]])
    history = model.score_request(raw.iloc[[0, 1, 3]])
    assert 0 <= cold <= 1
    assert 0 <= history <= 1
    np.testing.assert_allclose(
        history, model.scores(features, windows, np.array([3]))[0], atol=1e-7
    )
    with pytest.raises(ValueError, match="strictly earlier"):
        model.score_request(raw.iloc[[2, 3]])
    with pytest.raises(ValueError, match="strictly earlier"):
        model.score_request(raw.iloc[[3, 3]])


def test_ranking_pass_can_coexist_with_zero_operational_alerts():
    from src.evaluation.core import evaluate

    labels = np.r_[1, 1, np.zeros(398)]
    scores = np.r_[0.9, 0.89, np.full(398, 0.01)]
    result = evaluate(labels, scores, np.ones(400), np.arange(400), threshold=0.95)
    assert result["average_precision"] == 1
    assert result["budgets"]["0.005"]["recall"] == 1
    assert result["budgets"]["0.005"]["precision"] == 1
    assert result["n_alerts"] == result["tp"] == 0


def test_gru_bundle_metadata_digest_is_checked_before_load(tmp_path):
    from scripts.benchmark_sparkov_sequence import load_bundle

    (tmp_path / "comparison.json").write_text('{"threshold": 0.9}', encoding="utf-8")
    (tmp_path / "comparison.sha256").write_text("a" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="metadata digest"):
        load_bundle(tmp_path)
