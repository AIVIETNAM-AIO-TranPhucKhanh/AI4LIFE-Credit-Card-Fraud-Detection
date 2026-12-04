from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from config.ml_checks import DEMO_FEATURES, DEMO_POLICY, LABELS
from src.models.model_gates import fit_models, run_two_gates
from src.pipeline.model_delivery import demo_datasets
from src.preprocessing.data_checks import feature_matrix


def stub_model(scores):
    model = Mock()
    model.classes_ = [LABELS["legitimate"], LABELS["fraud"]]
    scores = np.array(scores)
    model.predict_proba.return_value = np.column_stack([1 - scores, scores])
    return model


def test_gate_one_filters_and_gate_two_makes_final_decision():
    features = pd.DataFrame({"amount": [10, 20, 30, 40]})
    ml = stub_model([0.10, DEMO_POLICY.ml_gate_threshold, 0.90, 0.90])
    network = stub_model([0.20, 0.90])

    result = run_two_gates((ml, network), features, DEMO_POLICY)

    assert result["passed_ml_gate"].tolist() == [False, False, True, True]
    assert result["flagged"].tolist() == [False, False, False, True]
    assert network.predict_proba.call_args.args[0].index.tolist() == [2, 3]


def test_network_is_skipped_when_no_transaction_qualifies():
    features = pd.DataFrame({"amount": [10]})
    network = stub_model([])

    result = run_two_gates((stub_model([0.01]), network), features, DEMO_POLICY)

    network.predict_proba.assert_not_called()
    assert not result["flagged"].any()


def test_preprocessing_fits_on_train_and_saved_models_keep_decisions(tmp_path):
    data = demo_datasets()["ulb"]
    train = data.iloc[:600].copy()
    validation = data.iloc[600:800].copy()
    validation.loc[validation.index[0], "amount"] = 1_000_000

    features = feature_matrix(train, DEMO_FEATURES)
    models = fit_models(features, train["is_fraud"])
    validation_features = feature_matrix(validation, DEMO_FEATURES)
    original = run_two_gates(models, validation_features, DEMO_POLICY)

    for model in models:
        assert np.allclose(
            model.named_steps["simpleimputer"].statistics_, features.median()
        )

    saved = tmp_path / "models.joblib"
    joblib.dump(models, saved)
    reloaded = joblib.load(saved)

    assert_frame_equal(
        original, run_two_gates(reloaded, validation_features, DEMO_POLICY)
    )
