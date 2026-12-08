"""Regression fixtures for the integration boundary and frozen registry identity."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_core_registry import fixture_bundle

from scripts.evaluate import validation_report, write_dashboard_report
from src.evaluation.comparison_report import read_comparison_report
from src.evaluation.metric_plots import render_report
from src.evaluation.report_contract import (
    read_dashboard_report,
    read_development_report,
    require_policy,
)
from src.features.native import RAW_FIELDS
from src.models.registry import BundleError, ModelUnavailable, Registry
from src.preprocessing.catalog import DevelopmentCatalog, load_catalog_development
from src.training.core import train

FIXTURES = Path(__file__).parent / "fixtures/synthetic"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_catalog(tmp_path, *, boundary=20, end=40):
    x = np.random.default_rng(42).normal(size=(40, 30))
    frame = pd.DataFrame(x, columns=RAW_FIELDS["ulb"])
    frame["Time"] = np.arange(len(frame))
    frame["Amount"] = frame["Amount"].abs()
    frame["Class"] = np.arange(len(frame)) % 2
    splits = {}
    for split, chunk in (("train", frame.iloc[:20]), ("validation", frame.iloc[20:])):
        path = tmp_path / f"{split}.csv"
        chunk.to_csv(path, index=False)
        splits[split] = {"file": path.name, "sha256": digest(path), "rows": len(chunk)}
    doc = {
        "schema_version": 1,
        "scope": "development",
        "dataset": "ulb",
        "source_sha256": "a" * 64,
        "validation_start": boundary,
        "development_end": end,
        "splits": splits,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    return manifest, doc


def test_catalog_to_fit_evaluate_and_export(tmp_path):
    path, _ = write_catalog(tmp_path)
    pin = digest(path)
    raw_train, raw_valid, train_y, valid_y, meta = load_catalog_development(
        "ulb", path, pin
    )
    assert len(raw_train) == len(raw_valid) == len(train_y) == len(valid_y) == 20
    assert meta["catalog_sha256"] == pin and meta["source_sha256"] == "a" * 64
    registry = tmp_path / "registry"
    report = train(
        "ulb",
        path,
        "syn-rc",
        registry,
        tmp_path / "reports",
        ["logistic"],
        catalog_sha256=pin,
        report_training=True,
    )
    row = report["models"]["logistic"]
    assert row["threshold_operator"] == ">=" and row["artifact_sha256"]
    evaluation = validation_report(
        "ulb", path, registry, "syn-rc-logistic", catalog_sha256=pin, as_comparison=True
    )
    run = tmp_path / "reports" / "ulb" / "syn-rc"
    _, training = read_dashboard_report(run / "training-comparison.json", "train")
    assert training["models"]["logistic"]["threshold"].hex() == row["threshold"].hex()
    bundled = validation_report(
        "ulb", path, registry, "syn-rc-logistic", catalog_sha256=pin, with_manifest=True
    )
    exported = write_dashboard_report(tmp_path / "dashboard-reports", bundled)
    _, dashboard_report = read_dashboard_report(
        exported / "comparison.json", "validation"
    )
    assert dashboard_report == evaluation
    with pytest.raises(FileExistsError):
        write_dashboard_report(tmp_path / "dashboard-reports", bundled)
    with pytest.raises(ValueError, match="limited to development"):
        read_dashboard_report(exported / "comparison.json", "holdout")
    output = tmp_path / "comparison.json"
    output.write_text(json.dumps(evaluation), encoding="utf-8")
    reread = read_development_report(output)
    assert reread["models"]["logistic"]["n_alerts"] == row["n_alerts"]
    assert reread["models"]["logistic"]["score_kind"] == "uncalibrated_priority"


@pytest.mark.parametrize(
    "failure",
    [
        "manifest",
        "holdout-name",
        "scope",
        "split",
        "digest",
        "symlink",
        "hardlink",
        "clock",
    ],
)
def test_catalog_rejects_unapproved_inputs(tmp_path, failure, make_symlink):
    path, doc = write_catalog(tmp_path, end=39 if failure == "clock" else 40)
    table = tmp_path / "validation.csv"
    if failure == "manifest":
        with pytest.raises(ValueError, match="trusted pin"):
            DevelopmentCatalog(path, "0" * 64, "ulb")
        return
    if failure == "holdout-name":
        doc["splits"]["validation"]["file"] = "fraudTest.csv"
    elif failure == "scope":
        doc["scope"] = "holdout"
    elif failure == "split":
        doc["splits"]["test"] = doc["splits"]["validation"].copy()
    elif failure == "digest":
        table.write_text("untrusted bytes\n", encoding="utf-8")
    elif failure in {"symlink", "hardlink"}:
        moved = table.rename(tmp_path / "unapproved.csv")
        if failure == "symlink":
            make_symlink(table, moved)
        else:
            table.hardlink_to(moved)
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        catalog = DevelopmentCatalog(path, digest(path), "ulb")
        catalog.read("validation")


def test_disallowed_split_does_not_open_path(tmp_path):
    path, _ = write_catalog(tmp_path)
    catalog = DevelopmentCatalog(path, digest(path), "ulb")
    with pytest.raises(ValueError, match="outside"):
        catalog.read("holdout")


def test_policy_acceptance_is_explicit_and_separate_from_ranking():
    criteria = json.loads(
        (FIXTURES / "synthetic-policy-criteria.json").read_text(encoding="utf-8")
    )
    empty = read_comparison_report(FIXTURES / "zero-alert.json")
    assert empty["models"]["logistic"]["average_precision"] == 1
    with pytest.raises(ValueError, match="Actual alerts"):
        require_policy(empty, criteria)
    supported = read_development_report(FIXTURES / "working-policy.json")
    require_policy(supported, criteria)
    with pytest.raises(ValueError, match="different model"):
        require_policy(supported, {**criteria, "model_version": "wrong"})
    with pytest.raises(ValueError, match="validation reports only"):
        read_development_report(FIXTURES / "sandbox-holdout-marker.json")


def test_policy_detects_inconsistent_workload():
    criteria = json.loads(
        (FIXTURES / "synthetic-policy-criteria.json").read_text(encoding="utf-8")
    )
    report = read_development_report(FIXTURES / "working-policy.json")
    report["models"]["logistic"]["n_alerts"] = 2
    with pytest.raises(ValueError, match="counts"):
        require_policy(report, criteria)


def test_plots_keep_ranking_and_fixed_policy_separate(tmp_path):
    ranking = read_development_report(FIXTURES / "ranking-comparison.json")
    policy = read_development_report(FIXTURES / "working-policy.json")
    assert render_report(ranking, tmp_path / "ranking") == 4
    assert not (tmp_path / "ranking/fixed-policy.png").exists()
    assert render_report(policy, tmp_path / "policy") == 4
    plot = tmp_path / "policy/fixed-policy.png"
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_frozen_mode_rejects_unknown_explicit_versions_and_writes(tmp_path):
    registry = Registry(tmp_path, frozen=True)
    meta, estimator = fixture_bundle()
    with pytest.raises(ModelUnavailable, match="explicit"):
        registry.load("ulb")
    with pytest.raises(ModelUnavailable):
        registry.load("ulb", "v1")
    with pytest.raises(BundleError, match="read-only"):
        registry.publish(meta, estimator)
    with pytest.raises(BundleError, match="read-only"):
        Registry(tmp_path).publish(
            {**meta, "model_version": "opt-r1-ulb-platt"}, estimator
        )


def test_frozen_registry_rejects_local_reseal_before_deserialization(
    tmp_path, monkeypatch
):
    metadata, model = fixture_bundle()
    registry = Registry(tmp_path)
    registry.publish(metadata, model)
    folder = tmp_path / "ulb/v1"
    from src.models import registry as module

    monkeypatch.setattr(
        module,
        "_frozen_models",
        lambda: {
            ("ulb", "v1"): {
                "metadata_sha256": digest(folder / "metadata.json"),
            }
        },
    )
    # Save the original trusted hash before changing both local metadata files.
    trusted = module._frozen_models()
    monkeypatch.setattr(module, "_frozen_models", lambda: trusted)
    changed = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    changed["threshold"] = 0.4375
    (folder / "metadata.json").write_text(json.dumps(changed), encoding="utf-8")
    (folder / "metadata.sha256").write_text(
        digest(folder / "metadata.json"), encoding="utf-8"
    )
    monkeypatch.setattr(
        module.joblib,
        "load",
        lambda *a, **k: pytest.fail("untrusted artifact reached deserialization"),
    )
    with pytest.raises(BundleError, match="trusted digest"):
        Registry(tmp_path, frozen=True).load("ulb", "v1")


def test_source_schemas_match_metadata_and_synthetic_examples(tmp_path):
    from jsonschema import Draft202012Validator

    config = Path(__file__).resolve().parents[1] / "config"
    manifest, _ = write_catalog(tmp_path)
    cases = {
        "development-catalog": [manifest],
        "registry-manifest": [config / "frozen-release.json"],
        "comparison-report": [
            FIXTURES / f"{name}.json"
            for name in ("ranking-comparison", "working-policy", "zero-alert")
        ],
        "policy-criteria": [FIXTURES / "synthetic-policy-criteria.json"],
    }
    for name, files in cases.items():
        validator = Draft202012Validator(
            json.loads((config / f"{name}.schema.json").read_text(encoding="utf-8"))
        )
        for file in files:
            validator.validate(json.loads(file.read_text(encoding="utf-8")))


def test_policy_rejects_unrecognized_criteria():
    criteria = json.loads(
        (FIXTURES / "synthetic-policy-criteria.json").read_text(encoding="utf-8")
    )
    report = read_development_report(FIXTURES / "working-policy.json")
    with pytest.raises(ValueError, match="Unsupported policy criteria"):
        require_policy(report, {**criteria, "max_fpr": 0})
