# Xuất các tập giao dịch đã chuẩn hóa cùng manifest.
import argparse
import json
import sys
from pathlib import Path

from src.preprocessing.training_data import (
    DATASETS,
    MANIFEST_FILE,
    write_training_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized train, validation and test data.")
    parser.add_argument("dataset", choices=("all", *DATASETS), nargs="?", default="all")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)

    failed = False
    for dataset in datasets:
        try:
            directory = write_training_splits(dataset, args.data_dir)
            manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
            print(directory)
            for split in manifest["splits"].values():
                first, last = split["first_time_seconds"], split["last_time_seconds"]
                clock = "" if first is None else f", {first:,} to {last:,} s"
                print(
                    f"{split['file']}  {split['rows']:,} rows, {split['frauds']:,} fraud "
                    f"({split['fraud_rate']:.3%}){clock}"
                )
        except (OSError, ValueError) as error:
            message = str(error).partition("\n")[0]
            print(f"Error: {dataset}: {message}", file=sys.stderr)
            failed = True
    if failed:
        parser.exit(1)

if __name__ == "__main__":
    main()
