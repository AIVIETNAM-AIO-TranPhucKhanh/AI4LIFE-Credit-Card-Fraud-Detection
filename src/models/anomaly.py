"""Isolation Forest ranking baseline for heterogeneous native feature profiles."""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline


class GenuineIsolationForest(BaseEstimator):
    """Fit the reference distribution on genuine training transactions.

    sklearn.score_samples is the negative isolation score. Its negation is the
    original normalized path-length score, with shorter paths yielding more risk.
    The binary-column interface only expresses rank; it has no probability calibration.
    """

    def __init__(self, preprocessing, options):
        self.preprocessing = preprocessing
        self.options = options

    def fit(self, features, labels):
        genuine = np.asarray(labels) == 0
        if not genuine.any():
            raise ValueError("Isolation reference needs genuine training transactions")
        self.pipeline_ = Pipeline(
            [
                ("preprocessing", self.preprocessing),
                ("forest", IsolationForest(**self.options)),
            ]
        )
        self.pipeline_.fit(features.loc[genuine])
        self.classes_ = np.array([0, 1])
        self.reference_rows_ = int(genuine.sum())
        return self

    def predict_proba(self, features):
        score = -self.pipeline_.score_samples(features)
        return np.column_stack((1.0 - score, score))
