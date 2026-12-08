"""Validated binary risk scores shared by fitting and serving."""

import numpy as np


def risk_scores(model, features):
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected a binary model with classes 0 and 1")
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.shape != (len(features), 2):
        raise ValueError("Unexpected estimator output shape")
    scores = probabilities[:, 1]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid estimator risk score")
    return scores
