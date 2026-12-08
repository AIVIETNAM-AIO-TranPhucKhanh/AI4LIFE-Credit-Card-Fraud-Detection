from pathlib import Path

import pytest

from src.evaluation.comparison_report import read_comparison_report
from src.evaluation.metric_plots import render_report

FIXTURE = Path(__file__).parent / "fixtures" / "core-comparison.json"


def test_writes_model_comparison_and_optional_fold_plot(tmp_path):
    report = read_comparison_report(FIXTURE)
    folds = ({**report, "fold_id": "first"}, {**report, "fold_id": "second"})
    output = tmp_path / "figures"
    assert render_report(report, output, folds=folds) == 5
    assert {path.name for path in output.iterdir()} == {
        "metrics-summary.png",
        "top-k-0.005.png",
        "top-k-0.01.png",
        "precision-recall.png",
        "ap-by-fold.png",
    }
    assert all(
        path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in output.iterdir()
    )


def test_current_core_report_renders_without_curves_or_folds(tmp_path):
    report = read_comparison_report(FIXTURE)
    for metrics in report["models"].values():
        del metrics["precision_recall_curve"]
    output = tmp_path / "validation"
    assert render_report(report, output) == 3
    assert not (output / "precision-recall.png").exists()


def test_rejects_fold_with_other_features_before_writing(tmp_path):
    report = read_comparison_report(FIXTURE)
    folds = ({**report, "feature_profile": "other"}, report)
    output = tmp_path / "incompatible"
    with pytest.raises(ValueError, match="same dataset"):
        render_report(report, output, folds=folds)
    assert not output.exists()
