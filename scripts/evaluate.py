"""Chấm lại validation với mô hình và ngưỡng đã đăng ký trong Core."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.evaluation.core import evaluate
from src.features.native import SPARKOV_COLD_PROFILE, FeatureSession, transaction_ids
from src.models.registry import DEFAULT_REGISTRY, Registry
from src.models.scoring import risk_scores
from src.preprocessing.catalog import load_catalog_development
from src.preprocessing.development import load_development
from src.training.core import AMOUNT_FIELDS


def validation_report(
    dataset,
    path,
    registry,
    version,
    *,
    cold=False,
    ulb_cohort="quarantine",
    catalog_sha256=None,
    with_manifest=False,
):
    if with_manifest and catalog_sha256 is None:
        raise ValueError("Dashboard export requires a pinned development catalog")
    meta, model = Registry(Path(registry)).load(dataset, version, cold=cold)
    train, valid, _, target, manifest = (
        load_development(dataset, path, ulb_cohort=ulb_cohort)
        if catalog_sha256 is None
        else load_catalog_development(
            dataset, path, catalog_sha256, ulb_cohort=ulb_cohort
        )
    )
    if (
        meta["data_fingerprint"] != manifest["source_sha256"]
        or (
            meta.get("catalog_sha256") is not None
            and meta["catalog_sha256"] != manifest.get("catalog_sha256")
        )
    ):
        raise ValueError("Evaluation source differs from the fitted bundle's source")
    cold_profile = meta["feature_profile"] == SPARKOV_COLD_PROFILE
    session = FeatureSession(dataset, sparkov_history=not cold_profile)
    if dataset == "sparkov" and not cold_profile:
        # Dùng giao dịch quá khứ từ train để khởi tạo cửa sổ lịch sử.
        session.transform(train)
    del train
    features = session.transform(valid)
    if list(features.columns) != meta["feature_names"]:
        raise ValueError("Evaluation features differ from the fitted bundle")
    scores = risk_scores(model, features)
    amount = valid[AMOUNT_FIELDS[dataset]]
    measured = evaluate(
        target, scores, amount, transaction_ids(dataset, valid), meta["threshold"],
        include_curve=with_manifest,
    )
    cohort = manifest.get("validation_cohort", "full")
    if with_manifest:
        if cohort != meta["evaluation"].get("cohort", "full"):
            raise ValueError("Dashboard export requires the registered validation cohort")
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        return {
            "schema_version": 1,
            "dataset": dataset,
            "model_version": meta["model_version"],
            "run_id": f"{meta['model_version']}-validation",
            "feature_profile": meta["feature_profile"],
            "evaluation_split": "validation",
            "holdout": "not scored",
            "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
            "models": {
                meta["model_name"]: {
                    **measured,
                    "cohort": cohort,
                    "model_version": meta["model_version"],
                    "artifact_sha256": meta["artifact_sha256"],
                    "score_semantics": meta["score_semantics"],
                    "threshold_operator": ">=",
                },
            },
        }, encoded
    return {
        "dataset": dataset,
        "model_version": meta["model_version"],
        "evaluation_split": "validation",
        "cohort": cohort,
        "source_sha256": manifest["source_sha256"],
        "evaluation": measured,
    }


def write_dashboard_report(root, result):
    report, manifest_bytes = result
    folder = Path(root) / report["dataset"]
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / report["run_id"]
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    # Công bố cùng lúc báo cáo và manifest để dashboard chỉ đọc lượt chạy hoàn chỉnh.
    with TemporaryDirectory(dir=folder, prefix=".evaluation-") as temp:
        run = Path(temp) / "run"
        run.mkdir()
        (run / "data-manifest.json").write_bytes(manifest_bytes)
        (run / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        run.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(AMOUNT_FIELDS), required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--data", type=Path, help="Historical verified source")
    sources.add_argument("--catalog", type=Path, help="Custodian-pinned development catalog")
    parser.add_argument("--catalog-sha256", help="Externally trusted catalog pin")
    parser.add_argument("--dashboard-reports", type=Path, help="Export a fresh validation report for the dashboard")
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
        with_manifest=args.dashboard_reports is not None,
    )
    if args.dashboard_reports is not None:
        print(write_dashboard_report(args.dashboard_reports, result))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
