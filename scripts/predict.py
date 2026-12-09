"""Local model discovery, single scoring, batch scoring and ordered CSV replay."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from src.models.registry import (
    BundleError,
    ModelUnavailable,
    open_registry,
)
from src.pipeline.inference import (
    InputError,
    csv_chunks,
    parse_json,
    record_frame,
    replay_clock,
    scoring_session,
)


def predict_csv(session, source, destination, chunk_size, replay):
    """Publish a complete CSV only after the whole stream has scored successfully."""
    if not 1 <= chunk_size <= 100_000:
        raise InputError("Chunk size must be between 1 and 100000.")
    if destination.exists():
        raise InputError("Output already exists; choose a new file.")
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".predictions-", delete=False
    ) as placeholder:
        temporary = Path(placeholder.name)
    try:
        # Close the stream before linking and removing it; Windows cannot delete
        # a file that is still open.
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = None
            last_time = None
            count = 0
            with source.open(encoding="utf-8-sig", newline="") as stream:
                for frame in csv_chunks(stream, chunk_size):
                    if replay:
                        last_time = replay_clock(session.dataset, frame, last_time)
                    rows = session.score(frame)
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    count += len(rows)
        # Hard-link publication cannot replace another concurrent writer's output.
        os.link(temporary, destination)
        return count
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        help="Registry directory (or AI4LIFE_REGISTRY).",
    )
    parser.add_argument("--frozen", action="store_true", default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="List available local bundles.")
    for name in ("single", "batch", "replay"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", required=True)
        command.add_argument(
            "--version",
            help="An immutable registry version; defaults to the selected model.",
        )
        command.add_argument(
            "--input",
            type=Path,
            required=True,
            help="Unlabelled JSON object (single) or CSV.",
        )
        if name == "single":
            command.add_argument(
                "--history", type=Path, help="Earlier Sparkov events as a JSON array"
            )
        else:
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args(argv)
    try:
        registry = open_registry(args.registry, frozen=args.frozen)
        if args.command == "models":
            result = registry.list_models()
        else:
            history_path = getattr(args, "history", None)
            wants_history = args.command == "replay" or history_path is not None
            if history_path is not None and args.dataset != "sparkov":
                raise InputError("Explicit history is supported only for Sparkov.")
            session = scoring_session(
                registry, args.dataset, args.version, history=wants_history
            )
            if args.command == "single":
                target = record_frame(
                    [parse_json(args.input.read_bytes())], args.dataset
                )
                if history_path is not None:
                    history = parse_json(history_path.read_bytes())
                    if not isinstance(history, list) or not history:
                        raise InputError("Provide a nonempty JSON history array.")
                    session.seed_sparkov(record_frame(history, args.dataset), target)
                result = session.score(target)[0]
            else:
                count = predict_csv(
                    session,
                    args.input,
                    args.output,
                    args.chunk_size,
                    args.command == "replay",
                )
                result = {"rows": count, "output": str(args.output)}
    except (InputError, BundleError, ModelUnavailable, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
