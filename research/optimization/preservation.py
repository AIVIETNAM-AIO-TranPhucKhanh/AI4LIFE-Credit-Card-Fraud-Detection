"""Verify the old local archive and original modification bytes, without modifying either."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from research.optimization.common import HISTORICAL_REPO, OLD, ROOT, save


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    original_path = os.getenv("AI4LIFE_ORIGINAL_CHECKOUT")
    if not original_path:
        raise ValueError(
            "AI4LIFE_ORIGINAL_CHECKOUT must identify the authorized checkout"
        )
    original_checkout = Path(original_path)
    prior = json.loads(
        (OLD.parent / "verification/EVIDENCE_INDEX.json").read_text(encoding="utf-8")
    )
    original = json.loads(
        (OLD.parent / "original-preservation-before.json").read_text(encoding="utf-8")
    )
    for base, files in (
        (original_checkout, original),
        (HISTORICAL_REPO, prior["files"]),
    ):
        for path, value in files.items():
            if digest(base / path) != value:
                raise ValueError(f"Preservation mismatch: {path}")
    git = ["git", "--no-optional-locks", "-C", str(original_checkout)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    assert head == prior["baseline"]
    result = {
        "baseline": head,
        "original_files": len(original),
        "historical_files": len(prior["files"]),
        "original_status": subprocess.check_output(
            [*git, "status", "-sb"], text=True
        ).splitlines(),
        "notebooks": {},
    }
    for base, files in (
        (original_checkout, original),
        (HISTORICAL_REPO, prior["files"]),
    ):
        for path, sha in files.items():
            if not path.endswith(".ipynb"):
                continue
            doc = json.loads((base / path).read_text(encoding="utf-8"))
            cells = [
                c for c in doc["cells"] if c["cell_type"] == "code" and c["source"]
            ]
            result["notebooks"][path] = {
                "sha256": sha,
                "code_cells": len(cells),
                "executed": sum(c["execution_count"] is not None for c in cells),
                "errors": sum(
                    o.get("output_type") == "error" for c in cells for o in c["outputs"]
                ),
            }
    save(ROOT / "audit/preservation.json", result)


if __name__ == "__main__":
    run()
