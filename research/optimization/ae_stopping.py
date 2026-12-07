"""Training-only early stopping and group-weighted reconstruction on development."""

from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from research.optimization.common import (
    BASE,
    PROFILES,
    ROOT,
    cohorts,
    cut,
    save,
    source_path,
)
from src.features.native import CATEGORICAL
from src.models.research import _dense_batch, bounded_preprocessor
from src.preprocessing.development import load_development


def run(profile):
    d = cohorts(profile)
    ds, _, clock = PROFILES[profile]
    tr, *_ = load_development(ds, source_path(ds))
    a = d.fit_stop
    split = cut(tr[clock].iloc[:a], 0.9)
    clean = d.y_train[:split] == 0
    enc = bounded_preprocessor(
        list(d.train), CATEGORICAL[ds], BASE, scale=True, clip=True
    )
    X = enc.fit_transform(d.train.iloc[:split].loc[clean])
    stop = enc.transform(d.train.iloc[split:a].loc[d.y_train[split:a] == 0])
    val = enc.transform(d.train.iloc[a : d.refit_stop].loc[d.tune_mask])
    labels = d.y_train[a : d.refit_stop][d.tune_mask]

    def errors(net, data, w):
        with torch.no_grad():
            pieces = []
            for i in range(0, data.shape[0], 2048):
                batch = torch.from_numpy(_dense_batch(data, slice(i, i + 2048)))
                pieces.append(((net(batch) - batch).square() * w).sum(1).numpy())
            return np.concatenate(pieces)

    for variant in ("fixed", "early_stop", "denoise_early", "group_early"):
        torch.manual_seed(42)
        torch.set_num_threads(4)
        rng = np.random.default_rng(42)
        width = X.shape[1]
        net = nn.Sequential(
            nn.Linear(width, 48),
            nn.ReLU(),
            nn.Linear(48, 8),
            nn.ReLU(),
            nn.Linear(8, 48),
            nn.ReLU(),
            nn.Linear(48, width),
        )
        opt = torch.optim.Adam(
            net.parameters(),
            lr=0.002,
            weight_decay=0.0001 if variant == "denoise_early" else 0,
        )
        w = torch.ones(width) / d.train.shape[1]
        bins = enc.output_indices_
        if variant == "group_early" and "category" in bins:
            for k in ("numeric", "category"):
                sl = bins[k]
                w[sl] = 0.5 / (sl.stop - sl.start)
        best = np.inf
        state = None
        losses = []
        for epoch in range(1, 9):
            order = rng.permutation(X.shape[0])
            for start in range(0, len(order), 2048):
                v = torch.from_numpy(_dense_batch(X, order[start : start + 2048]))
                corrupted = (
                    v * (torch.rand_like(v) > 0.1) if variant == "denoise_early" else v
                )
                loss = ((net(corrupted) - v).square() * w).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss = float(errors(net, stop, w).mean())
            losses.append(loss)
            if loss < best:
                best = loss
                state = deepcopy(net.state_dict())
                best_epoch = epoch
            elif variant != "fixed" and epoch - best_epoch >= 2:
                break
        if variant != "fixed":
            net.load_state_dict(state)
        s = errors(net, val, w)
        save(
            ROOT / "ae-stopping" / profile / (variant + ".json"),
            {
                "profile": profile,
                "variant": variant,
                "genuine_fit": int(clean.sum()),
                "genuine_stop": stop.shape[0],
                "selected_epoch": len(losses) if variant == "fixed" else best_epoch,
                "loss_curve": losses,
                "ap": float(average_precision_score(labels, s)),
                "fraud_median": float(np.median(s[labels == 1])),
                "genuine_median": float(np.median(s[labels == 0])),
            },
        )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
