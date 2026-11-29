from pathlib import Path
from secrets import randbits
from zipfile import BadZipFile

from scripts.prepare_sparkov import DEFAULT_TEST_ROWS, DEFAULT_TRAIN_ROWS, ShortErrorParser
from src.preprocessing.ieee_cis import prepare_ieee_cis
from src.preprocessing.sparkov import TEST_FILE, TRAIN_FILE, prepare_sparkov
from src.preprocessing.ulb import prepare_ulb


# Chọn dataset và cỡ mẫu. Bỏ qua seed để lấy mẫu mới mỗi lần chạy.
def main() -> None:
    parser = ShortErrorParser(description="Download a fraud dataset and create a random CSV sample.")
    parser.add_argument("dataset", choices=("sparkov", "ulb", "ieee-cis"))
    parser.add_argument("--rows", type=int, default=DEFAULT_TRAIN_ROWS, help=f"sample rows (default: {DEFAULT_TRAIN_ROWS})")
    parser.add_argument("--test-rows", type=int, help=f"Sparkov test rows (default: {DEFAULT_TEST_ROWS})")
    parser.add_argument("--seed", type=int, help="seed for reproducible sampling")
    args = parser.parse_args()

    if args.test_rows is not None and args.dataset != "sparkov":
        parser.error("--test-rows is only for Sparkov")

    # In đường dẫn đầy đủ và số giao dịch gian lận của từng tệp mẫu.
    data_dir = Path(__file__).resolve().parents[1] / "data"
    seed = args.seed if args.seed is not None else randbits(32)
    try:
        if args.dataset == "sparkov":
            test_rows = DEFAULT_TEST_ROWS if args.test_rows is None else args.test_rows
            raw_dir, sample_dir, train, test = prepare_sparkov(data_dir, args.rows, test_rows, seed)
            samples = [
                (sample_dir / TRAIN_FILE, train.rows, train.frauds),
                (sample_dir / TEST_FILE, test.rows, test.frauds),
            ]
        else:
            if args.dataset == "ulb":
                raw_dir, path, frauds = prepare_ulb(data_dir, args.rows, seed)
            else:
                raw_dir, path, frauds = prepare_ieee_cis(args.rows, seed, data_dir=data_dir)
            samples = [(path, args.rows, frauds)]
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        message = str(error).strip().partition("\n")[0] or "Data preparation failed"
        parser.exit(1, f"Error: {message}\n")

    print(f"Raw: {raw_dir}")
    print(f"Seed: {seed}")
    for path, rows, frauds in samples:
        print(f"{path} ({rows:,} rows, {frauds:,} fraud)")


if __name__ == "__main__":
    main()
