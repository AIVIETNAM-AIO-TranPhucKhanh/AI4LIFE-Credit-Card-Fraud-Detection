"""Reload a registered candidate and recompute its validation metrics at the fixed threshold."""

import argparse
import json
from pathlib import Path

from src.evaluation.core import evaluate
from src.features.native import SPARKOV_COLD_PROFILE, FeatureSession, transaction_ids
from src.models.registry import DEFAULT_REGISTRY, Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development
from src.training.core import AMOUNT_FIELDS


def validation_report(
    dataset, path, registry, version, *, cold=False, ulb_cohort="quarantine"
):
    meta, model = Registry(Path(registry)).load(dataset, version, cold=cold)
    train, valid, _, target, manifest = load_development(
        dataset, path, ulb_cohort=ulb_cohort
    )
    if meta["data_fingerprint"] != manifest["source_sha256"]:
        raise ValueError("Evaluation source differs from the fitted bundle's source")
    cold_profile = meta["feature_profile"] == SPARKOV_COLD_PROFILE
    session = FeatureSession(dataset, sparkov_history=not cold_profile)
    if dataset == "sparkov" and not cold_profile:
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
        "cohort": manifest.get("validation_cohort", "full"),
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
    parser.add_argument("--registry", type=Path, default=Path(DEFAULT_REGISTRY))
    parser.add_argument(
        "--cold", action="store_true", help="Select the Sparkov cold default"
    )
    parser.add_argument(
        "--ulb-cohort", choices=("quarantine", "full"), default="quarantine"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            validation_report(
                args.dataset,
                args.data,
                args.registry,
                args.version,
                cold=args.cold,
                ulb_cohort=args.ulb_cohort,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
