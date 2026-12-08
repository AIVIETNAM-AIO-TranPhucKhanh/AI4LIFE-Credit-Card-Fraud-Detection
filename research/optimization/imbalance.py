"""Paired loss ablation on ULB using the same train-only numeric representation."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
from torch import nn

from research.optimization.common import ROOT, cohorts, save
from src.evaluation.core import select_threshold


def run():
    data = cohorts("ulb")
    a, b = data.fit_stop, data.refit_stop
    X = data.train.iloc[:a]
    y = data.y_train[:a]
    scaler = StandardScaler().fit(X)
    x = torch.tensor(scaler.transform(X), dtype=torch.float32)
    val = torch.tensor(
        scaler.transform(data.train.iloc[a:b].loc[data.tune_mask]), dtype=torch.float32
    )
    Y = torch.tensor(y, dtype=torch.float32)
    ref = data.y_train[a:b][data.tune_mask]
    results = []
    for method, weight, gamma in [
        ("BCE", 1, 0),
        ("weighted_BCE", 20, 0),
        ("weighted_focal", 20, 2),
    ]:
        torch.manual_seed(42)
        torch.set_num_threads(4)
        rng = np.random.default_rng(42)
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        for _ in range(12):
            for batch in np.array_split(rng.permutation(a), int(np.ceil(a / 1024))):
                target = Y[batch]
                logits = model(x[batch])[:, 0]
                ce = nn.functional.binary_cross_entropy_with_logits(
                    logits, target, reduction="none"
                )
                loss = (
                    (1 + (weight - 1) * target) * (-torch.expm1(-ce)) ** gamma * ce
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            s = torch.sigmoid(model(val)[:, 0]).numpy()
        k = len(s) // 200
        # Threshold workload on a later half of the tuning block for loss diagnostics.
        mid = len(s) // 2
        t = select_threshold(s[:mid], 0.005)
        al = s[mid:] >= t
        results.append(
            {
                "method": method,
                "ap": float(average_precision_score(ref, s)),
                "logloss": float(log_loss(ref, s.astype(float))),
                "recall_at_k": float(
                    ref[np.argsort(-s, kind="stable")[:k]].sum() / ref.sum()
                ),
                "alerts": int(al.sum()),
                "fp": int((al & (ref[mid:] == 0)).sum()),
                "tp": int((al & (ref[mid:] == 1)).sum()),
            }
        )
    save(ROOT / "imbalance.json", results)


if __name__ == "__main__":
    run()
