"""Verify frozen ABI and optional authorized development replay from a trusted restore."""

import argparse
import hashlib
import json
import tempfile
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd

from src.features import ieee_native
from src.features.native import RAW_FIELDS, FeatureSession
from src.models.registry import Registry
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development, ulb_overlap

_REGISTRY = "experiments/optimization-r1/release-registry"
_PARENTS = "experiments/finalization/final-dev01"
_CLOCK = {"ieee-cis": "TransactionDT", "ulb": "Time"}


def score_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def development_features(source, dataset, profile, manifest):
    if dataset == "sparkov":
        train, valid, *_ = load_development(dataset, source)
    else:
        # Materialize exactly the development prefix before pandas opens it.
        count = manifest["train_rows"] + manifest.get(
            "validation_before_quarantine", manifest["validation_rows"]
        )
        with ExitStack() as stack:
            raw = (
                stack.enter_context(source.open("rb"))
                if dataset == "ulb"
                else stack.enter_context(
                    stack.enter_context(ZipFile(source)).open("train_transaction.csv")
                )
            )
            prefix = stack.enter_context(tempfile.TemporaryFile())
            for line in islice(raw, count + 1):
                prefix.write(line)
            prefix.seek(0)
            options = {}
            if dataset == "ieee-cis":
                options = {
                    "dtype": dict.fromkeys(
                        [ieee_native.KEY, *ieee_native.CATEGORICAL], "string"
                    ),
                    "keep_default_na": False,
                    "low_memory": False,
                }
            frame = pd.read_csv(prefix, usecols=RAW_FIELDS[dataset], **options)
        if (
            len(frame) != count
            or frame[_CLOCK[dataset]].max() >= manifest["holdout_start_time"]
        ):
            raise ValueError("Authorized development prefix does not match its bounds")
        if dataset == "ulb":
            frame["transaction_id"] = [f"ulb-row-{i}" for i in range(count)]
        train, valid = (
            frame.iloc[: manifest["train_rows"]],
            frame.iloc[manifest["train_rows"] :],
        )
        if dataset == "ulb":
            valid = valid.loc[~ulb_overlap(train, valid)]
    session = FeatureSession(dataset, sparkov_history=profile == "sparkov-history")
    fields = RAW_FIELDS[dataset] + (["transaction_id"] if dataset == "ulb" else [])
    session.transform(train[fields])
    return session.transform(valid[fields])


def run(restored, data, *, report_differences=False):
    root = restored / "payload/repo"
    locks = json.loads(
        (restored / "FROZEN_CANDIDATES.json").read_text(encoding="utf-8")
    )["candidates"]
    expected = json.loads(
        (restored / "payload/provenance/fixture-scores.json").read_text(
            encoding="utf-8"
        )
    )
    release = Registry(root / _REGISTRY, frozen=True)
    legacy = Registry(root / _PARENTS / "registry")
    if len(release.list_models()) != len(locks) or len(locks) != 4:
        raise ValueError("Release registry must have all four pinned versions")
    result = {}
    for item in locks:
        ds, version = item["dataset"], item["model_version"]
        profile = version.removeprefix("opt-r1-").removesuffix("-platt")
        metadata, model = release.load(ds, version)
        if metadata["artifact_sha256"] != item["artifact_sha256"] or (
            float(metadata["threshold"]).hex() != item["threshold_hex"]
        ):
            raise ValueError("Model identity differs from the accepted archive")
        _, parent = legacy.load(ds, item["parent_version"])
        calibration_file = (
            root
            / "experiments/optimization-r1/decisions"
            / profile
            / (metadata["model_name"] + "-calibrators.joblib")
        )
        platt, _ = joblib.load(calibration_file)
        for field in ("classes_", "coef_", "intercept_", "n_features_in_"):
            np.testing.assert_array_equal(
                getattr(model.calibrator, field), getattr(platt, field)
            )
        fixture = (
            restored / "payload/original/artifacts/core-v0.1.1/demo" / ds / "batch.csv"
        )
        options = (
            {"dtype": {"cc_num": "string", "trans_num": "string"}}
            if ds == "sparkov"
            else {}
        )
        raw = pd.read_csv(fixture, **options)
        features = FeatureSession(
            ds, sparkov_history=profile == "sparkov-history"
        ).transform(raw)
        if list(features.columns) != metadata["feature_names"]:
            raise ValueError("Runtime feature order differs from frozen metadata")
        base = risk_scores(parent, features)
        np.testing.assert_array_equal(base, risk_scores(model.estimator, features))
        values = risk_scores(model, features)
        row = {
            "fixture_rows": len(values),
            "score_sha256": score_digest(values),
            "base_score_sha256": score_digest(base),
            "alerts": int((values >= metadata["threshold"]).sum()),
            "threshold_hex": metadata["threshold"].hex(),
        }
        row["fixture_scores_match"] = all(
            row[k] == v for k, v in expected[profile].items()
        )
        if ds in data:
            manifest = json.loads(
                (root / _PARENTS / profile / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            outer = risk_scores(
                model, development_features(data[ds], ds, profile, manifest)
            )
            row.update(
                outer_rows=len(outer),
                outer_sha256=score_digest(outer),
                expected_outer_sha256=item["audit_score_sha256"],
                outer_matches=len(outer) == item["development_rows"]
                and score_digest(outer) == item["audit_score_sha256"],
            )
        if not report_differences and (
            not row["fixture_scores_match"] or not row.get("outer_matches", True)
        ):
            raise ValueError(f"Exact score replay mismatch for {profile}: {row}")
        result[profile] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restored", type=Path, required=True, help="Verified private archive restore"
    )
    parser.add_argument("--ulb", type=Path)
    parser.add_argument("--sparkov-train", type=Path)
    parser.add_argument("--ieee", type=Path)
    parser.add_argument(
        "--report-differences",
        action="store_true",
        help="Collect all differences and keep nonzero status on mismatch",
    )
    args = parser.parse_args()
    data = {
        ds: path
        for ds, path in {
            "ulb": args.ulb,
            "sparkov": args.sparkov_train,
            "ieee-cis": args.ieee,
        }.items()
        if path is not None
    }
    result = run(args.restored, data, report_differences=args.report_differences)
    print(json.dumps(result, indent=2))
    if not all(
        row["fixture_scores_match"] and row.get("outer_matches", True)
        for row in result.values()
    ):
        parser.exit(1, "Exact score replay mismatch\n")


if __name__ == "__main__":
    main()
