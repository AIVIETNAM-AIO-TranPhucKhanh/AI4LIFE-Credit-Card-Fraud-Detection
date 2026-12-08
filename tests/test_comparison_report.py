import json
from pathlib import Path

import pytest

from src.evaluation.comparison_report import read_comparison_report

FIXTURE = Path(__file__).parent / "fixtures" / "core-comparison.json"


def test_accepts_core_validation_summary_without_curve_points(tmp_path):
    report = read_comparison_report(FIXTURE)
    for model in report["models"].values():
        del model["precision_recall_curve"]
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert read_comparison_report(path) == report


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda model: model.update(cohort="different"), "same evaluation cohort"),
        (lambda model: model["budgets"]["0.005"].update(k=1), "floor"),
        (lambda model: model["precision_recall_curve"].update(recall=[1.0]), "paired"),
    ],
)
def test_rejects_incompatible_comparison_data(tmp_path, edit, match):
    report = read_comparison_report(FIXTURE)
    edit(report["models"]["logistic"])
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_comparison_report(path)


def test_accepts_zero_budget_in_small_cohorts(tmp_path):
    report = read_comparison_report(FIXTURE)
    for model in report["models"].values():
        model.update(rows=20, fraud_cases=1, fraud_prevalence=0.05)
        for budget in model["budgets"].values():
            budget.update(k=0, tp=0, recall=0.0, precision=None, fraud_amount_recall=0.0)
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert read_comparison_report(path) == report
