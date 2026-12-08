"""Reload a registered candidate and recompute its validation metrics at the fixed threshold."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.evaluation.core import evaluate
from src.evaluation.report_contract import (
    canonical_manifest,
    comparison_report,
    scored_model,
)
from src.features.native import SPARKOV_COLD_PROFILE, FeatureSession, transaction_ids
from src.models.calibration import CalibratedEstimator
from src.models.registry import open_registry
from src.models.scoring import risk_scores
from src.preprocessing.catalog import load_catalog_development
from src.preprocessing.development import load_development
from src.training.core import AMOUNT_FIELDS, write_new_json


def validation_report(
    dataset,
    path,
    registry,
    version,
    *,
    cold=False,
    ulb_cohort="quarantine",
    catalog_sha256=None,
    frozen=None,
    as_comparison=False,
    with_manifest=False,
):
    if with_manifest and catalog_sha256 is None:
        raise ValueError("Dashboard export requires a pinned development catalog")
    meta, model = open_registry(registry, frozen=frozen).load(
        dataset, version, cold=cold
    )
    cohort = (
        load_catalog_development(dataset, path, catalog_sha256, ulb_cohort=ulb_cohort)
        if catalog_sha256 is not None
        else load_development(dataset, path, ulb_cohort=ulb_cohort)
    )
    train, valid, _, target, manifest = cohort
    if (
        meta["data_fingerprint"] != manifest["source_sha256"]
        or (
            meta.get("catalog_sha256") is not None
            and meta["catalog_sha256"] != manifest.get("catalog_sha256")
        )
    ):
        raise ValueError("Evaluation source differs from the fitted bundle's source")
    cohort_name = manifest.get("validation_cohort", "full")
    if with_manifest and cohort_name != meta["evaluation"].get("cohort", "full"):
        raise ValueError("Dashboard export requires the registered validation cohort")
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
        target,
        scores,
        amount,
        transaction_ids(dataset, valid),
        meta["threshold"],
        include_curve=as_comparison or with_manifest,
    )
    if as_comparison or with_manifest:
        measured["cohort"] = cohort_name
        report = comparison_report(
            meta,
            scored_model(
                meta, measured, calibrated=isinstance(model, CalibratedEstimator)
            ),
            manifest,
        )
        return (report, manifest) if with_manifest else report
    return {
        "dataset": dataset,
        "model_version": meta["model_version"],
        "evaluation_split": "validation",
        "cohort": cohort_name,
        "source_sha256": manifest["source_sha256"],
        "evaluation": measured,
    }


def write_dashboard_report(root, result):
    report, manifest = result
    folder = Path(root) / report["dataset"]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / report["run_id"]
    # Publish the complete two-file envelope together, with a fresh run directory.
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=folder, prefix=".evaluation-") as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        (stage / "data-manifest.json").write_bytes(canonical_manifest(manifest))
        write_new_json(stage / "comparison.json", report)
        stage.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(AMOUNT_FIELDS), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--catalog", type=Path, help="Custodian-pinned development catalog"
    )
    source.add_argument("--data", type=Path, help="Historical verified source")
    parser.add_argument("--catalog-sha256", help="Externally trusted catalog pin")
    parser.add_argument(
        "--version", help="Defaults to the selected model for this dataset"
    )
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--frozen", action="store_true", default=None)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--comparison-output", type=Path, help="Fresh comparison JSON file"
    )
    output.add_argument(
        "--dashboard-reports",
        type=Path,
        help="Export a fresh validation report and its pinned manifest",
    )
    parser.add_argument(
        "--cold", action="store_true", help="Select the Sparkov cold default"
    )
    parser.add_argument(
        "--ulb-cohort", choices=("quarantine", "full"), default="quarantine"
    )
    args = parser.parse_args()
    if (args.catalog is None) != (args.catalog_sha256 is None):
        parser.error("--catalog and --catalog-sha256 must be supplied together")
    if args.dashboard_reports is not None and args.catalog is None:
        parser.error("--dashboard-reports requires a pinned development catalog")
    result = validation_report(
        args.dataset,
        args.catalog or args.data,
        args.registry,
        args.version,
        cold=args.cold,
        ulb_cohort=args.ulb_cohort,
        catalog_sha256=args.catalog_sha256,
        frozen=args.frozen,
        as_comparison=args.comparison_output is not None,
        with_manifest=args.dashboard_reports is not None,
    )
    if args.dashboard_reports is not None:
        print(write_dashboard_report(args.dashboard_reports, result))
    elif args.comparison_output is not None:
        write_new_json(args.comparison_output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
