import argparse
import json
from pathlib import Path

from src.evaluation.metric_plots import render_report


def main() -> None:
    """Read a delivery report and export its Matplotlib PNGs."""
    parser = argparse.ArgumentParser(
        description="Export fraud evaluation tables and charts"
    )
    parser.add_argument(
        "--report", type=Path, required=True, help="path to the bundle's report.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="fresh directory for the PNGs"
    )
    args = parser.parse_args()

    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        companion = args.report.with_name("plot-data.json")
        plot_data = (
            json.loads(companion.read_text(encoding="utf-8"))
            if companion.exists()
            else None
        )
        count = render_report(report, plot_data, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")

    if plot_data is None:
        print(
            "Summary tables only. Run release_model with --include-plot-data for the curves."
        )
    print(f"Wrote {count} PNGs to {args.output_dir}")


if __name__ == "__main__":
    main()
