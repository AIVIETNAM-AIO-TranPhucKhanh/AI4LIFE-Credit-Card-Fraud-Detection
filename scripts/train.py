"""Train and compare native candidates on development data, then register the winner."""

import argparse
from pathlib import Path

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
    parser.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    parser.add_argument("--reports", type=Path, default=Path("experiments"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    result = train(
        args.dataset,
        args.data,
        args.run_id,
        args.registry,
        args.reports,
        args.models,
        args.config,
    )
    print(
        f"Selected {result['winner']}; comparison: "
        f"{args.reports / args.dataset / args.run_id / 'comparison.json'}"
    )


if __name__ == "__main__":
    main()
