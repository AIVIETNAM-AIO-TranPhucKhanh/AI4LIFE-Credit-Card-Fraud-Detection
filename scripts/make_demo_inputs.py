"""Prepare a few unlabelled native inputs from the beginning of a training CSV."""

import argparse
import csv
import io
import json
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

from src.features.native import RAW_FIELDS
from src.preprocessing.development import verified_development_source
from src.preprocessing.ieee_development import training_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(RAW_FIELDS), required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New local demo directory."
    )
    args = parser.parse_args()
    fields = RAW_FIELDS[args.dataset]
    with ExitStack() as stack:
        source, _ = stack.enter_context(
            verified_development_source(args.dataset, args.train_csv)
        )
        binary = (
            stack.enter_context(training_table(source))
            if args.dataset == "ieee-cis"
            else source
        )
        src = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        stack.callback(src.detach)
        reader = csv.DictReader(src)
        if not set(fields).issubset(reader.fieldnames or ()):
            parser.error("Training CSV lacks required native fields.")
        rows = [
            {field: record[field] for field in fields} for record in islice(reader, 12)
        ]
    if not rows:
        parser.error("Training CSV contains no rows.")
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (args.output / "single.json").open("x", encoding="utf-8") as dst:
        json.dump(rows[0], dst, indent=2)
    with (args.output / "batch.csv").open("x", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} unlabelled transactions in {args.output}.")


if __name__ == "__main__":
    main()
