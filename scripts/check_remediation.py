"""Recheck v0.1.1 bundles on validation, including fixed label-delay sensitivities."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.core import evaluate
from src.evaluation.label_maturity import maturity_mask
from src.features.native import RAW_FIELDS, FeatureSession, transaction_ids
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development, ulb_overlap
from src.training.core import AMOUNT_FIELDS, write_new_json

RUNS = {
    "ulb": ("v011",),
    "sparkov": ("v011-history", "v011-cold"),
    "ieee-cis": ("v011",),
}
GAPS = {"ulb": 3600, "sparkov": 86400, "ieee-cis": 86400}


def subset_report(labels, scores, amounts, ids, threshold, mask):
    return evaluate(labels[mask], scores[mask], amounts[mask], ids[mask], threshold)


def checks(args):
    registry = Registry(args.registry)
    output = {}
    for dataset, path in (
        ("ulb", args.ulb),
        ("sparkov", args.sparkov),
        ("ieee-cis", args.ieee),
    ):
        cohort = "full" if dataset == "ulb" else "quarantine"
        train, valid, train_labels, labels, manifest = load_development(
            dataset, path, ulb_cohort=cohort
        )
        overlap = (
            ulb_overlap(train, valid)
            if dataset == "ulb"
            else np.zeros(len(valid), dtype=bool)
        )
        gap = GAPS[dataset]
        train_as_of = manifest.get(
            "validation_cutoff", manifest["validation_start_time"]
        )
        train_eligible = maturity_mask(dataset, train, train_as_of, gap)
        validation_eligible = maturity_mask(
            dataset, valid, manifest["validation_as_of"], gap
        )
        output[dataset] = {
            "source": manifest,
            "maturity_assumption": {
                "seconds": gap,
                "train_as_of": train_as_of,
                "validation_as_of": manifest["validation_as_of"],
                "train_excluded": int((~train_eligible).sum()),
                "train_excluded_fraud": int(train_labels[~train_eligible].sum()),
                "validation_full_excluded": int((~validation_eligible).sum()),
                "validation_full_excluded_fraud": int(
                    labels[~validation_eligible].sum()
                ),
                "scope": "hypothetical validation filter at existing threshold; fitted labels unchanged",
            },
            "runs": {},
        }
        amounts = valid[AMOUNT_FIELDS[dataset]].to_numpy()
        ids = np.asarray(transaction_ids(dataset, valid))
        for run in RUNS[dataset]:
            history = run == "v011-history"
            session = FeatureSession(dataset, sparkov_history=history)
            if history:
                session.transform(train)
            features = session.transform(valid)
            path = args.reports / dataset / run / "comparison.json"
            previous = json.loads(path.read_text(encoding="utf-8"))
            output[dataset]["runs"][run] = measured = {}
            for name, expected in previous["models"].items():
                version = expected["model_version"]
                meta, model = registry.load(dataset, version)
                if (
                    meta["data_fingerprint"] != manifest["source_sha256"]
                    or meta["feature_names"] != list(features)
                    or meta["raw_fields"] != RAW_FIELDS[dataset]
                ):
                    raise ValueError(
                        f"Incompatible validation manifest or features: {dataset}/{version}"
                    )
                scores = risk_scores(model, features)
                threshold = meta["threshold"]
                primary = subset_report(
                    labels, scores, amounts, ids, threshold, ~overlap
                )
                for key, value in primary.items():
                    if value != expected[key]:
                        raise ValueError(
                            f"Re-evaluation mismatch in {dataset}/{version}: {key}"
                        )
                measured[name] = {"validation": primary, "version": version}
                if name == previous["winner"] or dataset == "ulb":
                    measured[name]["assumed_delay"] = subset_report(
                        labels,
                        scores,
                        amounts,
                        ids,
                        threshold,
                        ~overlap & validation_eligible,
                    )
                if dataset == "ulb":
                    measured[name]["full_validation"] = evaluate(
                        labels, scores, amounts, ids, threshold
                    )
                    measured[name]["excluded_at_fixed_threshold"] = {
                        "rows": int(overlap.sum()),
                        "alerts": int(((scores >= threshold) & overlap).sum()),
                    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ulb", "sparkov", "ieee", "registry", "reports", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    write_new_json(args.output, checks(args))


if __name__ == "__main__":
    main()
