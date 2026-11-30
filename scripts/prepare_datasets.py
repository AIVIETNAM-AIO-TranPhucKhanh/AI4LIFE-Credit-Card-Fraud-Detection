import argparse
from pathlib import Path
from secrets import randbits
from zipfile import BadZipFile

from src.preprocessing.ieee_cis import prepare_ieee_cis
from src.preprocessing.sparkov import TEST_FILE, TRAIN_FILE, prepare_sparkov, prepare_sparkov_cards
from src.preprocessing.ulb import prepare_ulb

DEFAULT_ROWS = 25_000
DEFAULT_TEST_ROWS = 10_000


class ShortErrorParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"Error: {' '.join(message.split())}\n")


# Chọn dataset và cỡ mẫu. Bỏ qua seed để lấy mẫu mới mỗi lần chạy.
def main() -> None:
    parser = ShortErrorParser(description="Download a fraud dataset and create a random CSV sample.")
    parser.add_argument("dataset", choices=("sparkov", "ulb", "ieee-cis"))
    parser.add_argument("--rows", type=int, help=f"sample rows (default: {DEFAULT_ROWS})")
    parser.add_argument("--test-rows", type=int, help=f"Sparkov test rows (default: {DEFAULT_TEST_ROWS})")
    parser.add_argument("--cards", type=int, help="Sparkov cards to sample with their full history")
    parser.add_argument("--seed", type=int, help="seed for reproducible sampling")
    args = parser.parse_args()

    if args.dataset != "sparkov" and (args.test_rows is not None or args.cards is not None):
        parser.error("--test-rows and --cards are only for Sparkov")
    if args.cards is not None and (args.rows is not None or args.test_rows is not None):
        parser.error("Use --cards without --rows or --test-rows")

    # In đường dẫn đầy đủ và số giao dịch gian lận của từng tệp mẫu.
    data_dir = Path(__file__).resolve().parents[1] / "data"
    seed = args.seed if args.seed is not None else randbits(32)
    rows = DEFAULT_ROWS if args.rows is None else args.rows
    try:
        if args.dataset == "sparkov":
            if args.cards is None:
                test_rows = DEFAULT_TEST_ROWS if args.test_rows is None else args.test_rows
                raw_dir, sample_dir, train, test = prepare_sparkov(data_dir, rows, test_rows, seed)
            else:
                raw_dir, sample_dir, train, test = prepare_sparkov_cards(data_dir, args.cards, seed)
            samples = [
                (sample_dir / TRAIN_FILE, train.rows, train.frauds),
                (sample_dir / TEST_FILE, test.rows, test.frauds),
            ]
        else:
            if args.dataset == "ulb":
                raw_dir, path, frauds = prepare_ulb(data_dir, rows, seed)
            else:
                raw_dir, path, frauds = prepare_ieee_cis(rows, seed, data_dir=data_dir)
            samples = [(path, rows, frauds)]
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        message = str(error).strip().partition("\n")[0] or "Data preparation failed"
        parser.exit(1, f"Error: {message}\n")

    print(f"Raw: {raw_dir}")
    print(f"Seed: {seed}")
    for path, rows, frauds in samples:
        print(f"{path} ({rows:,} rows, {frauds:,} fraud)")


if __name__ == "__main__":
    main()
