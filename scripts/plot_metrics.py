import argparse
from pathlib import Path

from src.evaluation.metric_plots import render_report
from src.evaluation.report_contract import read_development_report


def main() -> None:
    """Read Core evaluation reports and export model comparison PNGs."""
    parser = argparse.ArgumentParser(
        description="Export fraud evaluation tables and charts"
    )
    parser.add_argument(
        "--report", type=Path, required=True, help="path to the Core comparison.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="fresh directory for the PNGs"
    )
    parser.add_argument(
        "--fold-report",
        type=Path,
        action="append",
        default=[],
        help="additional comparison.json for one fold; repeat in chronological order",
    )
    args = parser.parse_args()

    try:
        report = read_development_report(args.report)
        folds = tuple(read_development_report(path) for path in args.fold_report)
        count = render_report(report, args.output_dir, folds=folds)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")

    if not any(
        model.get("precision_recall_curve") for model in report["models"].values()
    ):
        print("The Core report has no Precision–Recall curve points.")
    print(f"Wrote {count} PNGs to {args.output_dir}")


if __name__ == "__main__":
    main()
