import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from research.optimization.common import cut
from research.optimization.decisions import cdf, reliability, workload
from src.models.calibration import CalibratedEstimator


def test_probability_policy_and_clock_boundaries():
    clocks = np.repeat(np.arange(10), 3)
    assert clocks[cut(clocks, 0.925) - 1] < clocks[cut(clocks, 0.925)]
    with pytest.raises(ValueError):
        cut(clocks[::-1], 0.5)
    y = np.array([0, 1, 0, 1])
    p = np.array([0.0, 1.0, 0.0, 1.0])
    assert reliability(y, p)["ece"] == 0
    assert workload(y, p, 0.5, np.array([10, 15, 5, 20]))["hypothetical_cost"] == 10
    assert cdf(np.array([0, 1, 1]), np.array([1]))[0] == 1


def test_portable_calibration(tmp_path):
    x = np.arange(8).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 0, 1, 0, 1])
    base = DummyClassifier(strategy="prior").fit(x, y)
    calibrated = CalibratedEstimator(base, LogisticRegression().fit(x, y))
    p = tmp_path / "score.joblib"
    joblib.dump(calibrated, p)
    np.testing.assert_array_equal(
        joblib.load(p).predict_proba(x), calibrated.predict_proba(x)
    )


def test_masked_lstm_skips_padded_steps():
    torch = pytest.importorskip("torch")
    from src.models.masked_lstm import network

    torch.manual_seed(42)
    net = network(2, 3)
    current = torch.tensor([[0.2, 0.7]])
    event = torch.tensor([[[0.3, 0.5, 1.0]]])
    pad = torch.tensor([[[99.0, -99.0, 0.0]]])
    with torch.inference_mode():
        torch.testing.assert_close(
            net(current, event), net(current, torch.cat([pad, event, pad], 1))
        )
        torch.testing.assert_close(net(current, pad), net(current, pad[:, :0]))


def test_paired_moving_block_weights_match_explicit_sampling():
    from research.optimization.uncertainty import block_weights

    rng = np.random.default_rng(42)
    starts = rng.integers(0, 8, size=4)
    explicit = np.concatenate(
        [np.arange(i, i + k) for i, k in zip(starts, [3, 3, 3, 1], strict=True)]
    )
    np.testing.assert_array_equal(
        block_weights(10, 3, np.random.default_rng(42)),
        np.bincount(explicit, minlength=10),
    )
