"""Sparkov LSTM with an explicit state mask for left-padded event histories."""

import numpy as np

from src.models.research import bounded_preprocessor
from src.models.sparkov_sequence import SparkovGRU, _batch


def network(width, hidden):
    import torch
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = nn.LSTMCell(width, hidden)
            self.head = nn.Sequential(
                nn.Linear(width + hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )

        def forward(self, current, past):
            h = current.new_zeros(len(current), hidden)
            c = torch.zeros_like(h)
            for step in past.unbind(dim=1):
                hn, cn = self.cell(step[:, :-1], (h, c))
                active = step[:, -1:].bool()
                h, c = torch.where(active, hn, h), torch.where(active, cn, c)
            return self.head(torch.cat([current, h], dim=1)).flatten()

    return Classifier()


class SparkovLSTM(SparkovGRU):
    def fit(self, features, windows, labels, stop):
        import torch

        torch.manual_seed(self.config["seed"])
        torch.set_num_threads(self.config["threads"])
        rng = np.random.default_rng(self.config["seed"])
        self.transform_ = bounded_preprocessor(
            features.columns, ["category"], self.config, scale=True, clip=True
        )
        self.transform_.fit(features.iloc[:stop])
        encoded = self._encode(features.iloc[:stop])
        self.input_width_ = encoded.shape[1]
        net = network(self.input_width_, self.options["width"])
        opt = torch.optim.Adam(net.parameters(), lr=0.002)
        pos = labels[:stop].sum()
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                min(20.0, np.sqrt((stop - pos) / pos)), dtype=torch.float32
            )
        )
        for _ in range(self.options["epochs"]):
            order = rng.permutation(stop)
            for i in range(0, stop, 2048):
                idx = order[i : i + 2048]
                loss = loss_fn(
                    net(*_batch(encoded, windows, idx)),
                    torch.from_numpy(labels[idx].astype("float32")),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.state_ = {
            k: v.detach().numpy().copy() for k, v in net.state_dict().items()
        }
        return self

    def scores(self, features, windows, indices):
        import torch

        torch.set_num_threads(self.config["threads"])
        net = network(self.input_width_, self.options["width"])
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.state_.items()})
        encoded = self._encode(features)
        with torch.inference_mode():
            return np.concatenate(
                [
                    torch.sigmoid(
                        net(*_batch(encoded, windows, indices[i : i + 4096]))
                    ).numpy()
                    for i in range(0, len(indices), 4096)
                ]
            ).astype(float)
