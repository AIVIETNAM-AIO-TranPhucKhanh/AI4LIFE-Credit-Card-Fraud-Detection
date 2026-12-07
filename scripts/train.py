# Chạy lệnh huấn luyện Core và lưu báo cáo so sánh trên dữ liệu phát triển.
import argparse
from pathlib import Path

from src.evaluation.core import DEFAULT_REPORTS
from src.models.registry import DEFAULT_REGISTRY
from src.training.core import (
    AMOUNT_FIELDS,
    CANDIDATES,
    DEFAULT_CANDIDATES,
    DEFAULT_CONFIG,
    train,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(AMOUNT_FIELDS), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Native raw CSV")
    parser.add_argument(
        "--run-id", required=True, help="New local experiment identifier"
    )
    parser.add_argument(
        "--models", "--model", nargs="+", choices=CANDIDATES, default=DEFAULT_CANDIDATES
    )
    parser.add_argument("--registry", type=Path, default=Path(DEFAULT_REGISTRY))
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--report-training",
        action="store_true",
        help="Also export in-sample metrics at the thresholds set on validation",
    )
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Fit Sparkov using transaction-only predictors",
    )
    args = parser.parse_args()
    result = train(
        args.dataset,
        args.data,
        args.run_id,
        args.registry,
        args.reports,
        args.models,
        args.config,
        cold=args.cold,
        report_training=args.report_training,
    )
    print(
        f"Selected {result['winner']}; comparison: "
        f"{args.reports / args.dataset / args.run_id / 'comparison.json'}"
    )


if __name__ == "__main__":
    main()
