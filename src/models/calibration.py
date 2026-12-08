"""Portable Platt-calibrated research estimator."""

import numpy as np
from scipy.special import logit

from src.models.scoring import risk_scores


def log_odds(score):
    return logit(np.clip(score, 1e-8, 1 - 1e-8)).reshape(-1, 1)


class CalibratedEstimator:
    """Explicit calibrated probability interface for one immutable base estimator."""

    def __init__(self, estimator, calibrator):
        self.estimator = estimator
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return self.calibrator.predict_proba(log_odds(risk_scores(self.estimator, X)))
