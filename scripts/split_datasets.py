# Lệnh xuất CSV cho từng tập và ghi thống kê về mốc chia, số dòng, tỷ lệ gian lận.
import argparse
import json
from pathlib import Path

from src.preprocessing.training_data import (
    DATASETS,
    MANIFEST_FILE,
    write_training_splits,
)


def main() -> None:
    # Tạo và tóm tắt các bản chia theo trình tự thời gian từ các tệp CSV gốc.
    parser = argparse.ArgumentParser(description="Create chronological train, validation and test CSVs.")
    parser.add_argument("dataset", choices=("all", *DATASETS), nargs="?", default="all")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)

    try:
        for dataset in datasets:
            directory = write_training_splits(dataset, args.data_dir)
            manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
            print(directory)
            for name, split in manifest["splits"].items():
                print(
                    f"{name}.csv  {split['rows']:,} rows, {split['frauds']:,} fraud "
                    f"({split['fraud_rate']:.3%}), "
                    f"{split['first_time_seconds']:,} to {split['last_time_seconds']:,} s"
                )
    except (OSError, ValueError) as error:
        message = str(error).partition("\n")[0]
        parser.exit(1, f"Error: {message}\n")

if __name__ == "__main__":
    main()
