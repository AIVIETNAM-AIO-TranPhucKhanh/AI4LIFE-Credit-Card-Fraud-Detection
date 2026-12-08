import argparse
import json
from pathlib import Path

from src.evaluation.report_contract import read_development_report, require_policy


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check a Core Engine comparison report"
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--criteria", type=Path, help="Authorized policy criteria JSON")
    args = parser.parse_args()
    try:
        report = read_development_report(args.report)
        if args.criteria is not None:
            require_policy(
                report, json.loads(args.criteria.read_text(encoding="utf-8"))
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")
    scope = (
        "report and policy checks"
        if args.criteria is not None
        else "report schema only"
    )
    print(
        f"Verified {scope} for {report['dataset']} / {report['evaluation_split']} / "
        f"{report['feature_profile']} ({len(report['models'])} models)"
    )


if __name__ == "__main__":
    main()
