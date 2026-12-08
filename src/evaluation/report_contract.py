"""Development report compatibility and explicitly configured policy checks."""

import hashlib
import json
import math
from pathlib import Path

from src.evaluation.comparison_report import (
    read_comparison_report,
    validate_comparison_report,
)

_CONTEXT_FIELDS = ("dataset", "feature_profile", "manifest_sha256")


def scored_model(metadata, evaluation, *, calibrated=False):
    """Extend the existing comparison row without changing its ranking fields."""
    return {
        **evaluation,
        "model_version": metadata["model_version"],
        "artifact_sha256": metadata["artifact_sha256"],
        "score_semantics": metadata["score_semantics"],
        "score_kind": "platt_probability" if calibrated else "uncalibrated_priority",
        "threshold_operator": ">=",
    }


def canonical_manifest(manifest):
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def comparison_report(metadata, evaluation, manifest):
    encoded = canonical_manifest(manifest)
    return {
        "schema_version": 1,
        "dataset": metadata["dataset"],
        "run_id": f"{metadata['model_version']}-validation",
        "feature_profile": metadata["feature_profile"],
        "evaluation_split": "validation",
        "holdout": "not scored",
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "models": {metadata["model_name"]: evaluation},
    }


def read_development_report(path):
    report = read_comparison_report(path)
    if report["evaluation_split"] != "validation":
        raise ValueError("This workflow accepts development validation reports only")
    return report


def read_dashboard_report(path, split):
    """Read an aggregate report paired with its exact development manifest."""
    path = Path(path)
    if split not in ("train", "validation"):
        raise ValueError("Dashboard reports are limited to development")
    filename = (
        "comparison.json" if split == "validation" else "training-comparison.json"
    )
    manifest_path = path.with_name("data-manifest.json")
    if (
        path.name != filename
        or path.resolve() != path
        or manifest_path.resolve() != manifest_path
    ):
        raise ValueError(
            "Use regular development reports in their original run directory"
        )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise TypeError("The development manifest must be a JSON object")
    report = validate_comparison_report(json.loads(path.read_bytes()), splits=(split,))
    digests = (
        hashlib.sha256(manifest_bytes).hexdigest(),
        hashlib.sha256(canonical_manifest(manifest)).hexdigest(),
    )
    if (
        report["manifest_sha256"] not in digests
        or report["dataset"] != path.parent.parent.name
        or report["dataset"] != manifest.get("dataset")
        or report["run_id"] != path.parent.name
        or report.get("holdout") != "not scored"
    ):
        raise ValueError("Development report does not match its run and manifest")
    return manifest, report


def report_matches_bundle(row, bundle):
    """Accept legacy aggregate rows and require exact matches for any extended fields."""
    threshold = row.get("threshold")
    return (
        row.get("model_version") == bundle["model_version"]
        and type(threshold) in (int, float)
        and float(threshold).hex() == float(bundle["threshold"]).hex()
        and row.get("artifact_sha256", bundle["artifact_sha256"])
        == bundle["artifact_sha256"]
        and row.get("score_semantics", bundle["score_semantics"])
        == bundle["score_semantics"]
        and row.get("threshold_operator", ">=") == ">="
        and row.get("score_kind")
        in (None, "platt_probability", "uncalibrated_priority")
        and (
            bundle.get("score_kind") is None
            or row.get("score_kind") == bundle["score_kind"]
        )
    )


def _count(row, key):
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer")
    return value


def _check_ratio(row, key, numerator, denominator):
    value = row.get(key)
    if not denominator:
        if key not in row or value is not None:
            raise ValueError(f"{key} must be null when its denominator is zero")
    elif type(value) not in (int, float) or not math.isclose(
        value, numerator / denominator, rel_tol=1e-10, abs_tol=1e-12
    ):
        raise ValueError(f"{key} is inconsistent with the policy counts")


def _fixed_policy(row):
    rows = _count(row, "rows")
    fraud = _count(row, "fraud_cases")
    tp, fp, fn, tn = (_count(row, key) for key in ("tp", "fp", "fn", "tn"))
    alerts = _count(row, "n_alerts")
    if rows <= 0 or (tp + fp + fn + tn, tp + fn, tp + fp) != (rows, fraud, alerts):
        raise ValueError("Fixed-threshold counts are inconsistent")
    threshold = row.get("threshold")
    if (
        row.get("threshold_operator") != ">="
        or type(threshold) not in (int, float)
        or not 0 <= threshold <= math.nextafter(1.0, math.inf)
    ):
        raise ValueError("Expected a finite Core threshold and the >= comparison")
    sha = row.get("artifact_sha256")
    if (
        not isinstance(sha, str)
        or len(sha) != 64
        or any(c not in "0123456789abcdef" for c in sha)
    ):
        raise ValueError("A valid artifact SHA-256 is required for policy acceptance")
    if (
        row.get("score_kind") not in ("platt_probability", "uncalibrated_priority")
        or not isinstance(row.get("score_semantics"), str)
        or not row["score_semantics"].strip()
    ):
        raise ValueError("Explicit score semantics are required for policy acceptance")
    cohort = row.get("cohort")
    if not isinstance(cohort, str) or not cohort.strip():
        raise ValueError(
            "An explicit validation cohort is required for policy acceptance"
        )
    _check_ratio(row, "alert_rate", alerts, rows)
    _check_ratio(row, "recall", tp, fraud)
    _check_ratio(row, "precision", tp, alerts)
    _check_ratio(row, "fpr", fp, rows - fraud)


def require_policy(report, criteria):
    """Apply operator-supplied floors to one pinned version and validation cohort."""
    if report.get("evaluation_split") != "validation" or not isinstance(criteria, dict):
        raise ValueError(
            "A development validation report and explicit criteria are required"
        )
    allowed = {
        *_CONTEXT_FIELDS,
        "model_name",
        "model_version",
        "cohort",
        "artifact_sha256",
        "min_alerts",
        "min_fraud_cases",
        "min_recall",
        "max_alert_rate",
    }
    unsupported = criteria.keys() - allowed
    if unsupported:
        raise ValueError(
            f"Unsupported policy criteria: {', '.join(sorted(unsupported))}"
        )
    if any(
        not criteria.get(key) or criteria[key] != report.get(key)
        for key in _CONTEXT_FIELDS
    ):
        raise ValueError("Policy criteria target a different report context")
    models = report.get("models", {})
    model = models.get(criteria.get("model_name"))
    if not model or any(
        not criteria.get(key) or criteria[key] != model.get(key)
        for key in ("model_version", "cohort", "artifact_sha256")
    ):
        raise ValueError("Policy criteria target a different model, artifact or cohort")
    _fixed_policy(model)
    min_alerts = _count(criteria, "min_alerts")
    min_fraud = _count(criteria, "min_fraud_cases")
    if min_fraud < 1:
        raise ValueError("Explicit policy criteria must require a positive fraud count")
    if model["fraud_cases"] < min_fraud or model["fraud_cases"] == model["rows"]:
        raise ValueError("Cohort is ineligible for policy acceptance")
    if model["n_alerts"] < min_alerts:
        raise ValueError("Actual alerts fall below the supplied minimum")
    for key in ("min_recall", "max_alert_rate"):
        if key not in criteria:
            continue
        value = criteria[key]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be a finite fraction in [0, 1]")
        if key == "min_recall" and model["recall"] < value:
            raise ValueError("Fixed-threshold recall falls below the supplied minimum")
        if key == "max_alert_rate" and model["alert_rate"] > value:
            raise ValueError("Actual alert rate exceeds the supplied maximum")
