"""Import the two hash-pinned local KAN-4 estimators and check unlabeled scoring parity."""

import argparse
import hashlib
import io
import json
import sys
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from src.features.native import RAW_FIELDS, FeatureSession
from src.models.registry import DEFAULT_REGISTRY, Registry
from src.models.scoring import risk_scores
from src.training.core import SCORE_SEMANTICS, environment

PROTOCOL_SHA = "d2c96875397e14c2c281493e464435e9f48f371c8bf31af5732313169e51a8c4"
SOURCES = ("src/fraud_data.py", "src/models/fraud_models.py")


def verified_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen evidence checksum mismatch: {path.name}")
    return data


@contextmanager
def pinned_modules(root, protocol):
    """Resolve the legacy pickle classes from exact protocol-pinned Python bytes."""
    original = {}
    try:
        with TemporaryDirectory() as temporary:
            for relative in SOURCES:
                path = root / relative
                copied = Path(temporary) / path.name
                copied.write_bytes(
                    verified_bytes(path, protocol["input_sha256"][relative])
                )
                name = relative.removesuffix(".py").replace("/", ".")
                original[name] = sys.modules.get(name)
                spec = spec_from_file_location(name, copied)
                module = module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
            yield
    finally:
        for name, value in original.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def import_frozen(root, registry_root):
    root = Path(root)
    protocol = json.loads(
        verified_bytes(root / "experiments/final/protocol.json", PROTOCOL_SHA)
    )
    path = root / "data/raw/creditcard.csv"
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != protocol["dataset_sha256"]
        ):
            raise ValueError("KAN-4 raw input checksum mismatch")
    # Only the feature columns of the very first 128 training transactions are decoded.
    raw = pd.read_csv(path, nrows=128, usecols=RAW_FIELDS["ulb"])
    raw["transaction_id"] = [f"kan4-parity-{index}" for index in range(len(raw))]
    features = FeatureSession("ulb").transform(raw)
    registry = Registry(Path(registry_root))
    versions = []
    with pinned_modules(root, protocol):
        for role, name in (("baseline", "logistic"), ("advanced", "catboost")):
            artifact = protocol["artifacts"][role]
            if (
                list(raw.drop(columns="transaction_id").columns)
                != artifact["input_columns"]
            ):
                raise ValueError("Frozen policy input schema differs")
            policy = joblib.load(
                io.BytesIO(verified_bytes(root / artifact["path"], artifact["sha256"]))
            )
            if (
                policy.experiment_id != artifact["experiment_id"]
                or policy.threshold != artifact["threshold"]
                or policy.model.steps[0][0] != "features"
                or policy.model.steps[0][1].mode != "base"
            ):
                raise ValueError("Incompatible frozen policy or projector")
            # Both archived pipelines start with the same stateless ordered column projection.
            # The remaining fitted sklearn/CatBoost stages work without the legacy python files.
            estimator = (
                policy.model.steps[1][1]
                if len(policy.model.steps) == 2
                else policy.model[1:]
            )
            original = policy.score_transactions(raw[RAW_FIELDS["ulb"]])
            scores = risk_scores(estimator, features)
            np.testing.assert_array_equal(scores, original["risk_score"])
            np.testing.assert_array_equal(
                scores >= policy.threshold, original["review_alert"]
            )
            relative = f"experiments/{role}/results.json"
            report = json.loads(
                verified_bytes(root / relative, protocol["input_sha256"][relative])
            )
            result = report["models"][artifact["experiment_id"]]
            version = f"kan4-frozen-v1-{name}"
            metadata = {
                "dataset": "ulb",
                "feature_profile": "ulb-native-v1",
                "schema_version": "1",
                "model_name": f"kan4-{name}",
                "model_version": version,
                "feature_names": list(features.columns),
                "raw_fields": RAW_FIELDS["ulb"],
                "threshold": policy.threshold,
                "data_fingerprint": protocol["dataset_sha256"],
                "score_semantics": SCORE_SEMANTICS,
                "environment": environment(),
                "training_config": {
                    "origin": "KAN-4",
                    "parameters": result["parameters"],
                    "artifact_sha256": artifact["sha256"],
                    "protocol_sha256": PROTOCOL_SHA,
                    "source_environment": report["environment"],
                },
                "evaluation": {
                    "evaluation_split": "historical KAN-4 primary validation",
                    "historical": result["validation"],
                    "parity_rows": len(raw),
                    "parity_max_abs_error": 0.0,
                },
            }
            try:
                registry.publish(metadata, estimator)
            except FileExistsError:
                # A retry may find one or both already exported. Prove compatibility before reuse.
                saved_meta, saved = registry.load("ulb", version)
                for key in metadata.keys() - {"environment"}:
                    if saved_meta[key] != metadata[key]:
                        raise ValueError(
                            "Existing frozen registration differs"
                        ) from None
                np.testing.assert_array_equal(risk_scores(saved, features), scores)
            versions.append(version)
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Local frozen KAN-4 checkout"
    )
    parser.add_argument("--registry", type=Path, default=Path(DEFAULT_REGISTRY))
    args = parser.parse_args()
    print("\n".join(import_frozen(args.source, args.registry)))


if __name__ == "__main__":
    main()
