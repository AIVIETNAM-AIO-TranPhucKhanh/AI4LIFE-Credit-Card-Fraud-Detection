"""Fit/serve adapters used by the development-only research runner."""

import itertools
import math

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.models.anomaly import GenuineIsolationForest


def clip_scaled(values):
    return np.clip(values, -8, 8).astype(np.float32)


def bounded_preprocessor(names, categorical, config, *, scale=False, clip=False):
    numeric = [name for name in names if name not in categorical]
    transform = StandardScaler() if scale else "passthrough"
    if clip:
        transform = Pipeline(
            [("scale", transform), ("clip", FunctionTransformer(clip_scaled))]
        )
    blocks = [("numeric", transform, numeric)]
    if categorical:
        blocks.append(
            (
                "category",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=config["min_category_frequency"],
                    max_categories=config["max_categories"],
                    dtype=np.float32,
                ),
                list(categorical),
            )
        )
    return ColumnTransformer(blocks, sparse_threshold=1.0)


def _dense_batch(data, indices):
    batch = data[indices]
    if issparse(batch):
        batch = batch.toarray()
    return np.asarray(batch, dtype=np.float32)


class GenuineAutoencoder(BaseEstimator):
    """Fit a bottleneck network on genuine rows, including its fitted preprocessing."""

    def __init__(self, preprocessing, options, seed, threads, device="cpu"):
        self.preprocessing = preprocessing
        self.options = options
        self.seed = seed
        self.threads = threads
        self.device = device

    def fit(self, features, labels):
        import torch
        from torch import nn

        genuine = np.asarray(labels) == 0
        if not genuine.any():
            raise ValueError("Autoencoder needs genuine training transactions")
        reference = self.preprocessing.fit_transform(features.loc[genuine])
        self.reference_rows_ = len_index = int(genuine.sum())
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        self.n_features_in_ = features.shape[1]
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS unavailable. Use cpu for the declared benchmark.")
        width, latent = self.options["width"], self.options["bottleneck"]
        dimensions = [reference.shape[1], width, latent, width, reference.shape[1]]
        layers = [nn.Linear(a, b) for a, b in itertools.pairwise(dimensions)]
        net = nn.Sequential(
            layers[0], nn.ReLU(), layers[1], nn.ReLU(), layers[2], nn.ReLU(), layers[3]
        ).to(self.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
        # Average squared residual per original input, including one categorical
        # residual per one-hot group, rather than dividing by expanded width.
        for _ in range(self.options["epochs"]):
            order = rng.permutation(len_index)
            for begin in range(0, len_index, 2048):
                batch = torch.from_numpy(
                    _dense_batch(reference, order[begin : begin + 2048])
                )
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = (net(batch) - batch).square().sum(
                    dim=1
                ).mean() / self.n_features_in_
                loss.backward()
                optimizer.step()
        # Retain portable NumPy weights; the server does not deserialize torch state.
        self.layers_ = [
            (
                layer.weight.detach().cpu().numpy().T.copy(),
                layer.bias.detach().cpu().numpy().copy(),
            )
            for layer in layers
        ]
        return self

    def predict_proba(self, features):
        inputs = self.preprocessing.transform(features)
        scores = np.empty(len(features), dtype=np.float64)
        for begin in range(0, len(features), 2048):
            stop = min(begin + 2048, len(features))
            batch = _dense_batch(inputs, slice(begin, stop))
            reconstructed = batch
            for weight, bias in self.layers_[:-1]:
                reconstructed = np.maximum(reconstructed @ weight + bias, 0)
            weight, bias = self.layers_[-1]
            residual = batch - (reconstructed @ weight + bias)
            error = (
                np.square(residual, dtype=np.float64).sum(axis=1) / self.n_features_in_
            )
            scores[begin:stop] = error / (1 + error)
        return np.column_stack((1 - scores, scores))


def build_candidate(name, features, categorical, labels, config, options):
    from src.training.core import make_model

    seed, threads = config["seed"], config["threads"]
    positives = int(np.sum(labels))
    weight = min(20.0, math.sqrt((len(labels) - positives) / positives))
    common = {"seed": seed, "threads": threads}
    if name in {"logistic", "catboost", "lightgbm"}:
        options = dict(options)
        if name in {"catboost", "lightgbm"}:
            options["scale_pos_weight"] = weight
        if name == "lightgbm":
            options.update(deterministic=True, force_col_wise=True, verbosity=-1)
        return make_model(
            name, list(features.columns), categorical, {**common, name: options}
        )

    names = list(features.columns)
    if name == "isolation_forest":
        transform = bounded_preprocessor(names, categorical, config, scale=True)
        return GenuineIsolationForest(
            transform, {**options, "random_state": seed, "n_jobs": threads}
        )
    neural = name in {"mlp", "autoencoder"}
    transform = bounded_preprocessor(
        names, categorical, config, scale=neural, clip=neural
    )
    if name == "autoencoder":
        return GenuineAutoencoder(transform, options, seed, threads, config["device"])
    if name == "random_forest":
        sample_cap = min(round(len(labels) * options["max_samples"]), 65_536)
        options = {**options, "max_samples": sample_cap}
        model = RandomForestClassifier(
            random_state=seed,
            n_jobs=threads,
            class_weight="balanced_subsample",
            **options,
        )
    elif name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            random_state=seed,
            n_jobs=threads,
            tree_method="hist",
            scale_pos_weight=weight,
            eval_metric="logloss",
            **options,
        )
    elif name == "mlp":
        model = MLPClassifier(
            random_state=seed,
            batch_size=2048,
            learning_rate_init=0.002,
            early_stopping=False,
            tol=0,
            n_iter_no_change=options["max_iter"],
            **{**options, "hidden_layer_sizes": tuple(options["hidden_layer_sizes"])},
        )
    else:
        raise ValueError(f"Unsupported research family: {name}")
    return Pipeline([("transform", transform), ("classifier", model)])


def fit_candidate(name, estimator, features, labels):
    if name == "mlp":
        positives = int(np.sum(labels))
        weight = min(20.0, math.sqrt((len(labels) - positives) / positives))
        return estimator.fit(
            features, labels, classifier__sample_weight=np.where(labels, weight, 1)
        )
    estimator.fit(features, labels)
    if name == "random_forest":
        # Parallel tree predictions accumulate in completion order, which can change
        # the last bits of tied scores. Keep parallel fit and a fixed serving reduction.
        estimator.named_steps["classifier"].set_params(n_jobs=1)
    return estimator
