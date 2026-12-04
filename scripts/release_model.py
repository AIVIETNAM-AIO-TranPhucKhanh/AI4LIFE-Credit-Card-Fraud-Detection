import argparse
from pathlib import Path

from src.pipeline.model_delivery import deliver_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate and deliver a fraud model candidate"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-version", required=True)
    parser.add_argument(
        "--include-plot-data",
        action="store_true",
        help="save aggregate curve points and confusion matrices for the Matplotlib reports",
    )
    args = parser.parse_args()

    try:
        deliver_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            code_version=args.code_version,
            include_plot_data=args.include_plot_data,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Verified bundle created at {args.output_dir}")


if __name__ == "__main__":
    main()
