"""Reload a registered candidate and recompute its validation metrics at the fixed threshold."""

import argparse
import json
from pathlib import Path

from src.evaluation.core import evaluate
from src.features.native import FeatureSession, transaction_ids
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development
from src.training.core import AMOUNT_FIELDS


def validation_report(dataset, path, registry, version):
    meta, model = Registry(Path(registry)).load(dataset, version)
    train, valid, _, target, manifest = load_development(dataset, path)
    if meta["data_fingerprint"] != manifest["source_sha256"]:
        raise ValueError("Evaluation source differs from the fitted bundle's source")
    session = FeatureSession(dataset)
    if dataset == "sparkov":
        # Seed the prior-only windows at exactly the end of fitting.
        session.transform(train)
    del train
    features = session.transform(valid)
    if list(features.columns) != meta["feature_names"]:
        raise ValueError("Evaluation features differ from the fitted bundle")
    scores = risk_scores(model, features)
    amount = valid[AMOUNT_FIELDS[dataset]]
    measured = evaluate(
        target, scores, amount, transaction_ids(dataset, valid), meta["threshold"]
    )
    return {
        "dataset": dataset,
        "model_version": meta["model_version"],
        "evaluation_split": "validation",
        "source_sha256": manifest["source_sha256"],
        "evaluation": measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(AMOUNT_FIELDS), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--version", help="Defaults to the selected model for this dataset"
    )
    parser.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    args = parser.parse_args()
    print(
        json.dumps(
            validation_report(args.dataset, args.data, args.registry, args.version),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
