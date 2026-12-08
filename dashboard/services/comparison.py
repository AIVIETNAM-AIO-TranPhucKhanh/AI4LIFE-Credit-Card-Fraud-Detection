# Đọc báo cáo của Core và ghép các bundle dùng chung bộ giao dịch phát triển.
import hashlib
import json
import os
import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from stat import S_ISREG

import streamlit as st

from dashboard.services.data_service import ROOT
from dashboard.services.model_service import registered_bundles
from src.evaluation.core import BUDGETS, DEFAULT_REPORTS, budget_count

MODEL_NAMES = {
    "dummy": "Dummy Classifier",
    "logistic": "Logistic Regression",
    "catboost": "CatBoost",
    "isolation_forest": "Isolation Forest",
    "lightgbm": "LightGBM",
}
METRICS = {
    "AP": ("average_precision", False),
    "AP lift": ("ap_lift", False),
    "Recall@K": ("recall", True),
    "Precision@K": ("precision", True),
    "Fraud Amount Recall@K": ("fraud_amount_recall", True),
}

@dataclass(frozen=True)
class Scope:
    dataset: str
    split: str
    profile: str
    manifest_sha256: str
    cohort: str
    rows: int
    fraud_cases: int

@dataclass(frozen=True)
class Fold:
    label: str
    cohort_sha256: str
    metrics: dict

@dataclass(frozen=True)
class Candidate:
    name: str
    version: str
    metrics: dict
    curve: tuple[tuple[float, ...], tuple[float, ...]] | None
    folds: tuple[Fold, ...]

    @property
    def label(self) -> str:
        return f"{MODEL_NAMES[self.name]} · {self.version}"

def metric_value(row: dict, metric: str, budget: float) -> float | None:
    key, at_k = METRICS[metric]
    return row["budgets"][str(budget)][key] if at_k else row[key]

def _bounded(value, upper=1) -> bool:
    # Tổng tiền được cộng theo thứ tự xếp hạng có thể chênh vài đơn vị dấu phẩy động.
    return (
        type(value) in (int, float)
        and 0 <= value <= upper + 1e-12
        and value < float("inf")
    )

def _valid_metrics(row, size: int, fraud: int) -> bool:
    if (
        not isinstance(row, dict)
        or row.get("rows") != size
        or row.get("fraud_cases") != fraud
        or row.get("fraud_prevalence") != fraud / size
        or not isinstance(row.get("budgets"), dict)
    ):
        return False
    if not all(
        key in row and (row[key] is None or _bounded(row[key], upper))
        for key, upper in (("average_precision", 1), ("ap_lift", float("inf")))
    ):
        return False
    for budget in BUDGETS:
        top = row["budgets"].get(str(budget))
        if not isinstance(top, dict) or top.get("k") != budget_count(size, budget):
            return False
        if not all(
            key in top and (top[key] is None or _bounded(top[key]))
            for key in ("recall", "precision", "fraud_amount_recall")
        ):
            return False
    return True

def _curve(row: dict) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    curve = row.get("precision_recall_curve")
    if not isinstance(curve, dict):
        return None
    recall, precision = curve.get("recall"), curve.get("precision")
    if (
        isinstance(recall, list)
        and isinstance(precision, list)
        and len(recall) == len(precision) >= 2
        and all(_bounded(value) for series in (recall, precision) for value in series)
        and all(a >= b for a, b in pairwise(recall))
    ):
        return tuple(recall), tuple(precision)
    return None

def _counts(size, fraud) -> bool:
    return type(size) is int and type(fraud) is int and size > 0 and 0 <= fraud <= size


def _folds(report: dict, split: str, name: str, version: str) -> tuple[Fold, ...]:
    folds = report.get("folds")
    if not isinstance(folds, list):
        return ()
    result = {}
    for fold in folds:
        if (
            not isinstance(fold, dict)
            or fold.get("evaluation_split") != split
            or not isinstance(fold.get("models"), dict)
        ):
            continue
        label, digest = fold.get("fold"), fold.get("cohort_sha256")
        row = fold["models"].get(name)
        if (
            not isinstance(label, str)
            or not label.strip()
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not isinstance(row, dict)
            or row.get("model_version") != version
        ):
            continue
        size, fraud = row.get("rows"), row.get("fraud_cases")
        if _counts(size, fraud) and _valid_metrics(row, size, fraud):
            result.setdefault(digest, Fold(label, digest, row))
    return tuple(result.values())


def _stamp(path: Path) -> tuple[int, ...] | None:
    if path.is_symlink():
        return None
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    if S_ISREG(info.st_mode):
        return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return None

@st.cache_data(show_spinner=False, max_entries=64)
def _report(path: Path, stamps: tuple) -> tuple[dict, str, dict]:
    manifest_bytes = path.with_name("data-manifest.json").read_bytes()
    manifest, report = json.loads(manifest_bytes), json.loads(path.read_bytes())
    if not isinstance(manifest, dict) or not isinstance(report, dict):
        raise TypeError("Invalid Core report")
    return manifest, hashlib.sha256(manifest_bytes).hexdigest(), report

def _scope(
    path: Path, split: str, manifest: dict, digest: str, report: dict
) -> Scope | None:
    dataset, profile = report.get("dataset"), report.get("feature_profile")
    size, fraud = manifest.get(f"{split}_rows"), manifest.get(f"{split}_fraud")
    cohort = (
        manifest.get("validation_cohort", "full") if split == "validation" else "full"
    )
    if (
        dataset != path.parent.parent.name
        or dataset != manifest.get("dataset")
        or report.get("run_id") != path.parent.name
        or report.get("manifest_sha256") != digest
        or report.get("evaluation_split") != split
        or report.get("holdout") != "not scored"
        or not isinstance(profile, str)
        or not isinstance(report.get("models"), dict)
        or cohort not in ("quarantine", "full")
        or not _counts(size, fraud)
    ):
        return None
    return Scope(dataset, split, profile, digest, cohort, size, fraud)

def _candidates(
    scope: Scope, manifest: dict, report: dict, entries: dict
) -> dict[str, Candidate]:
    models = {}
    for name, row in report["models"].items():
        if name not in MODEL_NAMES or not _valid_metrics(
            row, scope.rows, scope.fraud_cases
        ):
            continue
        version = row.get("model_version")
        if not isinstance(version, str):
            continue
        bundle = entries.get((scope.dataset, scope.profile, name, version))
        alerts = row.get("n_alerts")
        threshold = row.get("threshold")
        if (
            bundle is None
            or bundle["data_fingerprint"] != manifest.get("source_sha256")
            or (
                bundle.get("catalog_sha256") is not None
                and bundle["catalog_sha256"] != manifest.get("catalog_sha256")
            )
            or type(threshold) not in (float, int)
            or bundle["threshold"] != threshold
            or float(bundle["threshold"]).hex() != float(threshold).hex()
            or row.get("artifact_sha256", bundle["artifact_sha256"]) != bundle["artifact_sha256"]
            or row.get("score_semantics", bundle["score_semantics"]) != bundle["score_semantics"]
            or row.get("threshold_operator", ">=") != ">="
            or type(alerts) is not int
            or not 0 <= alerts <= scope.rows
            or row.get("cohort", "full") != scope.cohort
        ):
            continue
        # Khớp các chỉ số validation với bản đã được lưu trong bundle Core.
        if scope.split == "validation" and any(
            row.get(key) != bundle["evaluation"].get(key)
            for key in (
                "rows",
                "fraud_cases",
                "average_precision",
                "ap_lift",
                "budgets",
                "n_alerts",
            )
        ):
            continue
        curve = _curve(row)
        registered_curve = bundle["evaluation"].get("precision_recall_curve")
        if (
            scope.split == "validation"
            and registered_curve is not None
            and row.get("precision_recall_curve") != registered_curve
        ):
            curve = None
        models[version] = Candidate(
            name, version, row, curve, _folds(report, scope.split, name, version)
        )
    return models

def comparison_catalog(root: Path = ROOT) -> dict[Scope, dict[str, Candidate]]:
    _, bundles = registered_bundles(root, verify_artifacts=True)
    if not bundles:
        return {}
    entries = {
        (
            row["dataset"],
            row["feature_profile"],
            row["model_name"],
            row["model_version"],
        ): row
        for row in bundles
    }
    directory = Path(
        os.getenv("AI4LIFE_REPORTS", str(root / DEFAULT_REPORTS))
    ).resolve()
    groups = {}
    for path in sorted(directory.glob("*/*/comparison.json")):
        if path.parent.is_symlink() or path.parent.parent.is_symlink():
            continue
        validation, validation_scope = {}, None
        # Chỉ đọc báo cáo train của lượt chạy đã hoàn tất validation.
        for split, file in (
            ("validation", path),
            ("train", path.with_name("training-comparison.json")),
        ):
            try:
                stamps = (_stamp(file), _stamp(file.with_name("data-manifest.json")))
                if None in stamps:
                    break
                manifest, digest, report = _report(file, stamps)
            except (OSError, TypeError, ValueError):
                break
            scope = _scope(file, split, manifest, digest, report)
            if scope is None:
                break
            models = _candidates(scope, manifest, report, entries)
            if split == "validation":
                validation, validation_scope = models, scope
            elif validation_scope is not None and (
                scope.profile == validation_scope.profile
                and scope.manifest_sha256 == validation_scope.manifest_sha256
            ):
                models = {
                    version: row
                    for version, row in models.items()
                    if version in validation
                }
            else:
                break
            if models:
                groups.setdefault(scope, {}).update(models)
    return groups
