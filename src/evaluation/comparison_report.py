"""Read and validate the Core Engine comparison report used by visualizations."""

import json
import math
import re
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

BUDGETS = ("0.005", "0.01")


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")  # noqa: TRY004 - existing report API
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def _rate(value, field, *, nullable=True, upper=1):
    if nullable and value is None:
        return
    if type(value) not in (float, int) or not 0 <= value <= upper:
        raise ValueError(f"{field} must be between zero and one")


def _validate_curve(curve, model):
    curve = _object(curve, f"{model}.precision_recall_curve")
    recall, precision = curve.get("recall"), curve.get("precision")
    if (
        not isinstance(recall, list)
        or not isinstance(precision, list)
        or len(recall) != len(precision)
        or len(recall) < 2
    ):
        raise ValueError(f"{model}: expected paired precision and recall points")
    for value in (*recall, *precision):
        _rate(value, f"{model}.precision_recall_curve", nullable=False)
    if any(right > left for left, right in pairwise(recall)):
        raise ValueError(f"{model}: curve recall must be in descending order")


def _validate_metrics(metrics, name):
    rows, fraud = metrics.get("rows"), metrics.get("fraud_cases")
    if type(rows) is not int or type(fraud) is not int or rows <= 0 or not 0 <= fraud <= rows:
        raise ValueError(f"{name}: invalid transaction or fraud count")
    prevalence = metrics["fraud_prevalence"]
    _rate(prevalence, f"{name}.fraud_prevalence", nullable=False)
    if not math.isclose(prevalence, fraud / rows):
        raise ValueError(f"{name}: fraud prevalence does not match the counts")
    _rate(metrics["average_precision"], f"{name}.average_precision")
    lift = metrics["ap_lift"]
    if lift is not None and (type(lift) not in (float, int) or not math.isfinite(lift) or lift < 0):
        raise ValueError(f"{name}: AP lift must be finite and nonnegative")

    budgets = _object(metrics.get("budgets"), f"{name}.budgets")
    for budget in BUDGETS:
        values = _object(budgets.get(budget), f"{name}.budgets[{budget}]")
        k = values.get("k")
        if type(k) is not int or k != int(Decimal(budget) * rows):
            raise ValueError(f"{name}: K at {budget} must equal floor(rows × budget)")
        for metric in ("recall", "precision", "fraud_amount_recall"):
            # Summing currency in different orders can place amount recall slightly above one.
            upper = 1 + 1e-12 if metric == "fraud_amount_recall" else 1
            _rate(values[metric], f"{name}.budgets[{budget}].{metric}", upper=upper)

    curve = metrics.get("precision_recall_curve")
    if curve is not None:
        _validate_curve(curve, name)
    return rows, fraud, metrics.get("cohort")


def read_comparison_report(path: Path) -> dict:
    """Read one Core comparison.json covering a single feature profile and evaluation cohort."""
    return validate_comparison_report(json.loads(path.read_text(encoding="utf-8")))


def validate_comparison_report(report, *, splits=("validation", "test", "holdout")):
    report = _object(report, "report")
    for field in ("dataset", "run_id", "feature_profile", "manifest_sha256"):
        _text(report.get(field), field)
    if not re.fullmatch(r"[a-fA-F0-9]{64}", report["manifest_sha256"]):
        raise ValueError("manifest_sha256 must be a SHA-256 digest")
    if report.get("evaluation_split") not in splits:
        raise ValueError("evaluation_split is outside the allowed report scope")
    models = _object(report.get("models"), "models")
    if not models:
        raise ValueError("comparison report must contain at least one model")

    seen_versions = set()
    cohort = None
    for name, metrics in models.items():
        _text(name, "model name")
        metrics = _object(metrics, name)
        version = _text(metrics.get("model_version"), f"{name}.model_version")
        if version in seen_versions:
            raise ValueError(f"duplicate model version: {version}")
        seen_versions.add(version)
        model_cohort = _validate_metrics(metrics, name)
        if cohort is not None and cohort != model_cohort:
            raise ValueError("all models must report the same evaluation cohort and row counts")
        cohort = model_cohort
    return report
