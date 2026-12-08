"""Replay only the frozen 09–13 aggregate notebooks in a fresh output directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile

import nbformat
from nbclient import NotebookClient

_BOOKS = (
    "09_optimization_imbalance",
    "10_calibration_policy",
    "11_hybrid_robustness",
    "12_sequence_comparison",
    "13_development_benchmark",
)
_TABLES = (
    "ablations",
    "calibration",
    "policies",
    "reliability",
    "leaderboard",
    "subgroups",
    "resources",
    "latency",
)
_TRACES = (
    "imbalance.json",
    "sequence/summary.json",
    "stress/ulb.json",
    "stress/sparkov-cold.json",
    "stress/sparkov-history.json",
    "stress/ieee-cis.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restored", type=Path, required=True, help="Verified private restore"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory outside the restore"
    )
    args = parser.parse_args()
    source = args.restored.resolve(strict=True)
    dest = args.output.resolve()
    if dest.is_relative_to(source):
        parser.error("Notebook output must stay outside the private restore")
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("tables", "sequence", "stress", "figures", "notebooks"):
        (dest / name).mkdir()
    repo = source / "payload/repo"
    archive_tables = repo / "experiments/optimization-r1"
    for relative in (*_TRACES, *(f"tables/{name}.csv" for name in _TABLES)):
        copyfile(archive_tables / relative, dest / relative)
    os.environ.update(AI4LIFE_RESEARCH_RUN=str(dest), MPLBACKEND="Agg")
    checkout = Path(__file__).resolve().parents[1]
    evidence = []
    for name in _BOOKS:
        file = repo / "research/notebooks" / f"{name}.ipynb"
        book = nbformat.read(file, as_version=4)
        client = NotebookClient(
            book,
            timeout=120,
            kernel_name="python3",
            resources={"metadata": {"path": str(checkout)}},
        )
        client.execute()
        nbformat.write(book, dest / "notebooks" / file.name)
        evidence.append(
            {
                "notebook": file.name,
                "input_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "executed": sum(
                    c.cell_type == "code" and c.execution_count is not None
                    for c in book.cells
                ),
            }
        )
    figures = sorted(p.name for p in (dest / "figures").glob("*.png"))
    assert len(figures) == len(_BOOKS)
    print(json.dumps({"notebooks": evidence, "figures": figures}, indent=2))


if __name__ == "__main__":
    main()
