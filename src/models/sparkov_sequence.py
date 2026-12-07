"""Bounded per-card Sparkov sequences. Card IDs group events but are never predictors."""

import itertools
from collections import deque

import numpy as np
from sklearn.base import BaseEstimator

from src.features.native import FeatureSession, _sparkov_dates, _tokens
from src.models.research import bounded_preprocessor


def past_indices(clocks, cards, ids, length):
    """Right-align indices of strictly earlier events. Freeze the whole clock group."""
    if length < 1 or len(clocks) != len(cards) or len(cards) != len(ids):
        raise ValueError("Invalid sequence arrays")
    if np.any(clocks[1:] < clocks[:-1]):
        raise ValueError("Sequence input must be chronological")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate sequence transaction ID")
    windows = np.full((len(clocks), length), -1, dtype=np.int32)
    history = {}
    starts = np.r_[0, np.flatnonzero(clocks[1:] != clocks[:-1]) + 1, len(clocks)]
    for lo, hi in itertools.pairwise(starts):
        for i in range(lo, hi):
            previous = history.get(cards[i])
            if previous:
                windows[i, -len(previous) :] = previous
        indices = range(lo, hi)
        if hi - lo > 1:
            indices = sorted(indices, key=ids.__getitem__)
        for i in indices:
            previous = history.get(cards[i])
            if previous is None:
                previous = history[cards[i]] = deque(maxlen=length)
            previous.append(i)
    return windows


def sequence_features(raw, length):
    clocks = _sparkov_dates(raw["trans_date_trans_time"]).to_numpy()
    cards = _tokens(raw["cc_num"], allow_int=True).to_numpy()
    keys = _tokens(raw["trans_num"]).to_numpy()
    features = FeatureSession("sparkov", sparkov_history=False).transform(raw)
    return features, past_indices(clocks, cards, keys, length)


def _network(input_width, hidden):
    from torch import nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_width + 1, hidden, batch_first=True)
            self.output = nn.Sequential(
                nn.Linear(hidden + input_width, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )

        def forward(self, current, past):
            _, hidden_state = self.gru(past)
            available = past[:, :, -1].any(dim=1, keepdim=True)
            import torch

            return self.output(
                torch.cat([current, hidden_state[0] * available], dim=1)
            )[:, 0]

    return Network()


def _batch(encoded, history, indices):
    import torch

    current = encoded[indices]
    indices_past = history[indices]
    mask = indices_past >= 0
    past = np.zeros((*mask.shape, encoded.shape[1] + 1), dtype=np.float32)
    past[..., :-1][mask] = encoded[indices_past[mask]]
    past[..., -1] = mask
    return torch.from_numpy(current), torch.from_numpy(past)


class SparkovGRU(BaseEstimator):
    """Research-only variant with request-scoped history and a no-history path."""

    def __init__(self, config, options, length):
        self.config = config
        self.options = options
        self.length = length

    def _encode(self, features):
        encoded = self.transform_.transform(features)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        return encoded.astype(np.float32, copy=False)

    def fit(self, features, windows, labels, stop):
        import torch

        torch.set_num_threads(self.config["threads"])
        torch.manual_seed(self.config["seed"])
        rng = np.random.default_rng(self.config["seed"])
        self.transform_ = bounded_preprocessor(
            list(features.columns), ["category"], self.config, scale=True, clip=True
        )
        train = features.iloc[:stop]
        self.transform_.fit(train)
        encoded = self._encode(train)
        net = _network(encoded.shape[1], self.options["width"])
        optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
        positives = int(labels[:stop].sum())
        weight = min(20.0, np.sqrt((stop - positives) / positives))
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(weight, dtype=torch.float32)
        )
        for _ in range(self.options["epochs"]):
            order = rng.permutation(stop)
            for start in range(0, stop, 2048):
                indices = order[start : start + 2048]
                current, past = _batch(encoded, windows, indices)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(
                    net(current, past),
                    torch.from_numpy(labels[indices].astype("float32")),
                )
                loss.backward()
                optimizer.step()
        self.state_ = {
            key: value.detach().numpy().copy()
            for key, value in net.state_dict().items()
        }
        self.input_width_ = encoded.shape[1]
        return self

    def scores(self, features, windows, indices):
        import torch

        torch.set_num_threads(self.config["threads"])
        net = _network(self.input_width_, self.options["width"])
        net.load_state_dict(
            {key: torch.from_numpy(value) for key, value in self.state_.items()}
        )
        net.eval()
        encoded = self._encode(features)
        with torch.inference_mode():
            parts = []
            for start in range(0, len(indices), 4096):
                batch = _batch(encoded, windows, indices[start : start + 4096])
                parts.append(torch.sigmoid(net(*batch)).numpy())
        return np.concatenate(parts).astype(np.float64)

    def score_request(self, raw):
        """Score the last row. All prior rows must be strictly earlier and same-card."""
        if raw.empty:
            raise ValueError("A target is required")
        dates = _sparkov_dates(raw["trans_date_trans_time"])
        cards = _tokens(raw["cc_num"], allow_int=True)
        if (
            not cards.eq(cards.iat[-1]).all()
            or not dates.iloc[:-1].lt(dates.iat[-1]).all()
        ):
            raise ValueError(
                "History must be strictly earlier and belong to the target card"
            )
        features, windows = sequence_features(raw, self.length)
        return float(self.scores(features, windows, np.array([len(raw) - 1]))[0])
