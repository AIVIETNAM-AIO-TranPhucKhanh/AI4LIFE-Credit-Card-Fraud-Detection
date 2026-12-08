"""Train and compare native candidates on development data, then register the winner."""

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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--catalog", type=Path, help="Custodian-pinned development catalog"
    )
    source.add_argument("--data", type=Path, help="Historical verified source")
    parser.add_argument("--catalog-sha256", help="Externally trusted catalog pin")
    parser.add_argument(
        "--run-id", required=True, help="New local experiment identifier"
    )
    parser.add_argument(
        "--models", "--model", nargs="+", choices=CANDIDATES, default=DEFAULT_CANDIDATES
    )
    parser.add_argument("--registry", type=Path, default=Path(DEFAULT_REGISTRY))
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument(
        "--report-training",
        action="store_true",
        help="Also report in-sample metrics at validation thresholds",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Fit Sparkov using transaction-only predictors",
    )
    args = parser.parse_args()
    if (args.catalog is None) != (args.catalog_sha256 is None):
        parser.error("--catalog and --catalog-sha256 must be supplied together")
    result = train(
        args.dataset,
        args.catalog or args.data,
        args.run_id,
        args.registry,
        args.reports,
        args.models,
        args.config,
        cold=args.cold,
        catalog_sha256=args.catalog_sha256,
        report_training=args.report_training,
    )
    print(
        f"Selected {result['winner']}; comparison: "
        f"{args.reports / args.dataset / args.run_id / 'comparison.json'}"
    )


if __name__ == "__main__":
    main()
