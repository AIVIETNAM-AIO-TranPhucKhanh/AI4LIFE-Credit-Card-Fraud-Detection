import argparse
from pathlib import Path
from secrets import randbits
from zipfile import BadZipFile

from src.preprocessing.sparkov import TEST_FILE, TRAIN_FILE, prepare_sparkov

DEFAULT_TRAIN_ROWS = 25_000
DEFAULT_TEST_ROWS = 10_000

class ShortErrorParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"Error: {' '.join(message.split())}\n")

def main() -> None:
    # Số dòng và seed quyết định mẫu. Khi bỏ trống seed, mỗi lần chạy chọn seed mới.
    parser = ShortErrorParser(
        description="Download Sparkov and create random train/test samples.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train-rows", type=int, default=DEFAULT_TRAIN_ROWS, help="number of train rows",
    )
    parser.add_argument(
        "--test-rows", type=int, default=DEFAULT_TEST_ROWS, help="number of test rows",
    )
    parser.add_argument("--seed", type=int, help="seed for reproducible sampling")
    args = parser.parse_args()

    # In thư mục lưu, seed, số dòng và số ca gian lận của hai tệp.
    data_dir = Path(__file__).resolve().parents[1] / "data"
    seed = args.seed if args.seed is not None else randbits(32)
    try:
        raw_dir, sample_dir, train, test = prepare_sparkov(
            data_dir, args.train_rows, args.test_rows, seed,
        )
    except (OSError, ValueError, BadZipFile) as error:
        message = str(error).strip().partition("\n")[0].rstrip() or "Data preparation failed"
        parser.exit(1, f"Error: {message}\n")

    print(f"Raw data: {raw_dir}")
    print(f"Samples (seed {seed}): {sample_dir}")
    for filename, summary in ((TRAIN_FILE, train), (TEST_FILE, test)):
        print(f"{filename}: {summary.rows:,} rows, {summary.frauds:,} fraud cases")

if __name__ == "__main__":
    main()
