import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config.ml_checks import LABELS, QualityPolicy


def fit_models(features: pd.DataFrame, target: pd.Series) -> tuple:
    if set(target) != set(LABELS.values()):
        raise ValueError("pooled training data must contain both label classes")
    ml = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=41),
    )
    network = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(8,), solver="lbfgs", max_iter=1000, random_state=41
        ),
    )
    return ml.fit(features, target), network.fit(features, target)


def fraud_scores(model, features: pd.DataFrame) -> np.ndarray:
    """Select the probability column for the configured fraud class."""
    positive_column = list(model.classes_).index(LABELS["fraud"])
    scores = model.predict_proba(features)[:, positive_column]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("model returned an invalid fraud score")
    return scores


def run_two_gates(
    models: tuple, features: pd.DataFrame, policy: QualityPolicy
) -> pd.DataFrame:
    ml, network = models
    ml_scores = fraud_scores(ml, features)
    eligible = ml_scores > policy.ml_gate_threshold

    network_scores = np.full(len(features), np.nan)
    if eligible.any():
        network_scores[eligible] = fraud_scores(network, features.loc[eligible])

    return pd.DataFrame(
        {
            "passed_ml_gate": eligible,
            "ranking_score": np.where(eligible, network_scores, 0.0),
            "flagged": eligible & (network_scores > policy.network_threshold),
        },
        index=features.index,
    )
