import argparse
from pathlib import Path

from src.evaluation.comparison_report import read_comparison_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a Core Engine comparison report")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = read_comparison_report(args.report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(
        f"Verified {report['dataset']} / {report['evaluation_split']} / "
        f"{report['feature_profile']} ({len(report['models'])} models)"
    )


if __name__ == "__main__":
    main()
