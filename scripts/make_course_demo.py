"""Generate a synthetic ULB development catalog and unlabelled serving inputs."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from src.features.native import RAW_FIELDS

RUN_ID = "course-demo"
VERSION = f"{RUN_ID}-logistic"
SPLIT_SIZE = 40


def make_demo(output):
    output.mkdir(mode=0o700)
    fields = RAW_FIELDS["ulb"]
    rng = random.Random(42)
    rows = []
    for index in range(2 * SPLIT_SIZE):
        label = int(index % 5 == 0)
        row = {field: round(rng.gauss(0, 1), 6) for field in fields}
        row.update(Time=index, V1=row["V1"] + label, Amount=rng.randint(1, 100))
        rows.append({**row, "Class": label})

    splits = {}
    source_digest = hashlib.sha256()
    for split, records in (
        ("train", rows[:SPLIT_SIZE]),
        ("validation", rows[SPLIT_SIZE:]),
    ):
        path = output / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, [*fields, "Class"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        payload = path.read_bytes()
        source_digest.update(payload)
        splits[split] = {
            "file": path.name,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "rows": len(records),
        }

    manifest = {
        "schema_version": 1,
        "scope": "development",
        "dataset": "ulb",
        "source_sha256": source_digest.hexdigest(),
        "validation_start": SPLIT_SIZE,
        "development_end": len(rows),
        "splits": splits,
    }
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (output / "catalog.json").write_bytes(payload)

    inputs = [
        {field: row[field] for field in fields}
        for row in rows[SPLIT_SIZE : SPLIT_SIZE + 3]
    ]
    (output / "single.json").write_text(
        json.dumps(inputs[0], indent=2) + "\n", encoding="utf-8"
    )
    with (output / "batch.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(inputs)
    request = {"dataset": "ulb", "version": VERSION, "transaction": inputs[0]}
    (output / "request.json").write_text(
        json.dumps(request, indent=2) + "\n", encoding="utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New demo directory")
    args = parser.parse_args()
    output = args.output.parent.resolve() / args.output.name
    try:
        print(make_demo(output))
    except OSError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
