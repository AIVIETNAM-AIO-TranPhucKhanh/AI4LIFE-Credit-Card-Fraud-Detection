"""Budgeted positive-unlabeled development study. Only the mask builder sees full training labels."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from benchmark import SEED, STARTS, TEMPORAL, get_roles
from lightgbm import LGBMClassifier
from metrics import cutoff, decisions
from r2_io import (
    HERE,
    MASTER,
    PRIVATE,
    atomic_json,
    checkpoint,
    digest,
    read,
    verify_checkpoint,
)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

CONFIG = MASTER / "RESEARCH_PROTOCOLS/R2-SPARKOV-WEAK-03.json"


def mask_observed(y, rate, seed):
    positives = np.flatnonzero(y == 1)
    chosen = np.random.default_rng(seed).permutation(positives)[
        : max(1, int(len(positives) * rate))
    ]
    labels = np.zeros(len(y), dtype="int8")
    labels[chosen] = 1
    return labels


def train_deviation(x, observed, token, path):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    m = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    optim = torch.optim.Adam(m.parameters(), lr=0.001)
    ref = torch.randn(5000)
    shift, scale = ref.mean(), ref.std(unbiased=False)
    step = 0
    if path.exists():
        s = torch.load(path, map_location="cpu", weights_only=False)
        if s["token"] != token:
            raise ValueError("incompatible neural checkpoint")
        m.load_state_dict(s["model"])
        optim.load_state_dict(s["optimizer"])
        rng.bit_generator.state = s["numpy_rng"]
        torch.set_rng_state(s["torch_rng"])
        step = s["step"]
        shift, scale = s["shift"], s["scale"]
    positive = np.flatnonzero(observed)
    unlabeled = np.flatnonzero(~observed.astype(bool))
    x = torch.from_numpy(x)
    for i in range(step, 200):
        indices = np.r_[rng.choice(unlabeled, 128), rng.choice(positive, 128)]
        z = (m(x[indices]).flatten() - shift) / scale
        loss = 0.5 * (z[:128].abs().mean() + torch.relu(5 - z[128:]).mean())
        optim.zero_grad()
        loss.backward()
        optim.step()
        if (i + 1) % 50 == 0:
            tmp = path.with_suffix(".partial")
            torch.save(
                {
                    "token": token,
                    "step": i + 1,
                    "model": m.state_dict(),
                    "optimizer": optim.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "numpy_rng": rng.bit_generator.state,
                    "shift": shift,
                    "scale": scale,
                    "scheduler": None,
                    "early_stopping": None,
                    "use_fixed_steps": True,
                },
                tmp,
            )
            os.replace(tmp, path)
    m.eval()

    def score(xnew):
        with torch.inference_mode():
            return m(torch.from_numpy(xnew)).numpy().ravel()

    return score


def measure(s, p, ev):
    t = cutoff(p, 0.005)
    y = ev.y.to_numpy()
    ix = np.lexsort((ev.id.to_numpy(dtype=str), -s))[: int(np.floor(len(s) * 0.005))]
    return {
        "ap": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "at_half_percent_prior_unlabeled_policy": decisions(y, s, ev.amt.to_numpy(), t),
        "precision_at_k": float(y[ix].mean()),
        "recall_at_k": float(y[ix].sum() / y.sum()),
        "k": len(ix),
    }


def main():
    weak_hash = digest(CONFIG)
    assert weak_hash == read(HERE / "R2-040-WEAK-REGISTERED.json")["protocol_sha256"]
    verify_checkpoint("R2-001-FEATURES")
    verify_checkpoint("R2-014-FOLD")
    frame = pd.read_parquet(
        PRIVATE / "sparkov-development.parquet", columns=TEMPORAL + ["id", "time", "y"]
    )
    roles, meta = get_roles(frame, STARTS[-1])
    train, ev, op = (roles[k] for k in ("train", "eval", "policy"))
    numeric = [s for s in TEMPORAL if s != "category"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["category"],
            ),
        ]
    )
    x = pre.fit_transform(train[TEMPORAL]).astype("float32")
    xo = pre.transform(op[TEMPORAL]).astype("float32")
    xe = pre.transform(ev[TEMPORAL]).astype("float32")
    xhash = hashlib.sha256(x.tobytes()).hexdigest()
    started = time.perf_counter()
    iforest = IsolationForest(
        n_estimators=100, max_samples=256, n_jobs=2, random_state=SEED
    ).fit(x)
    s = -iforest.score_samples(xe)
    p = -iforest.score_samples(xo)
    baseline = measure(s, p, ev)
    baseline["seconds"] = time.perf_counter() - started
    archive = ev[["id", "time", "y", "amt"]].copy()
    archive["iforest"] = s
    records = {}
    for rate in [0.01, 0.1]:
        for seed in [907, 1907, 2907]:
            name = f"{int(rate * 100):02d}-{seed}"
            cp = "R2-04-WEAK-" + name
            output = HERE / ("weak-" + name + ".json")
            vector = PRIVATE / ("weak-" + name + ".parquet")
            if (HERE / (cp + ".json")).exists():
                status = verify_checkpoint(cp)
                assert status["weak_protocol_sha256"] == weak_hash and status[
                    "runner_sha256"
                ] == digest(Path(__file__))
                records[name] = read(output)
                continue
            obs = mask_observed(train.y.to_numpy(), rate, seed)
            mh = hashlib.sha256(obs.tobytes()).hexdigest()
            key = "|".join(
                [
                    weak_hash,
                    meta["train"]["ordered_ids_sha256"],
                    mh,
                    xhash,
                    digest(Path(__file__)),
                ]
            )
            ck = PRIVATE / ("deviation-" + name + ".pt")
            r = {
                "label_mask_sha256": mh,
                "train_positives_revealed": int(obs.sum()),
                "train_rows": len(obs),
                "unlabeled_rows": int(len(obs) - obs.sum()),
                "hidden_fraud_count_after_evaluation_for_audit": int(
                    train.y.sum() - obs.sum()
                ),
                "models": {},
            }
            v = archive[["id", "time", "y", "amt"]].copy()
            for method in ["deviation", "weak_tree"]:
                start = time.perf_counter()
                if method == "deviation":
                    use = train_deviation(x, obs, key, ck)
                else:
                    tree = LGBMClassifier(
                        n_estimators=90,
                        num_leaves=15,
                        min_child_samples=50,
                        learning_rate=0.08,
                        random_state=SEED,
                        n_jobs=2,
                        deterministic=True,
                        force_col_wise=True,
                        class_weight="balanced",
                        verbosity=-1,
                    )
                    tree.fit(x, obs)

                    def use(z, tree=tree):
                        return tree.booster_.predict(z, num_threads=2)

                sp = use(xo)
                se = use(xe)
                metrics = measure(se, sp, ev)
                metrics["seconds"] = time.perf_counter() - start
                r["models"][method] = metrics
                v[method] = se
            tmp = vector.with_suffix(".partial")
            v.to_parquet(tmp, index=False)
            os.replace(tmp, vector)
            atomic_json(output, r)
            checkpoint(
                cp,
                [output, vector, ck],
                weak_protocol_sha256=weak_hash,
                runner_sha256=digest(Path(__file__)),
                rate=rate,
                mask_seed=seed,
            )
            records[name] = r
    summ = {}
    for rate in [1, 10]:
        selected = [v for k, v in records.items() if k.startswith(f"{rate:02d}-")]
        delta = [
            r["models"]["deviation"]["ap"] - r["models"]["weak_tree"]["ap"]
            for r in selected
        ]
        summ[str(rate)] = {
            "devnet_ap": [r["models"]["deviation"]["ap"] for r in selected],
            "weak_tree_ap": [r["models"]["weak_tree"]["ap"] for r in selected],
            "mean_paired_delta": float(np.mean(delta)),
            "wins": sum(d > 0 for d in delta),
            "label_counts": [r["train_positives_revealed"] for r in selected],
        }
    xfile = HERE / "weak-summary.json"
    atomic_json(
        xfile,
        {
            "label_scope": "positive-unlabeled; no oracle-clean sampling; thresholds estimated from unlabeled policy scores; evaluation labels used only for metrics",
            "cohort": meta,
            "unlabeled_iforest": baseline,
            "supervised_fixed15_reference_ap": read(HERE / "fold4-results.json")[
                "models"
            ]["lgbm.fixed15.temporal"]["ap"],
            "fraction_percent": summ,
            "trials": records,
        },
    )
    fp = PRIVATE / "iforest-score.parquet"
    tmp = fp.with_suffix(".partial")
    archive.to_parquet(tmp, index=False)
    os.replace(tmp, fp)
    checkpoint(
        "R2-049-WEAK-ANALYSIS",
        [xfile, fp],
        weak_protocol_sha256=weak_hash,
        runner_sha256=digest(Path(__file__)),
        seed=SEED,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
