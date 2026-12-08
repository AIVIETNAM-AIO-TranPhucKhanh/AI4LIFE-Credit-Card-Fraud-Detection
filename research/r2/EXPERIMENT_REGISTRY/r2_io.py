"""Local experiment identity, paths and atomic persistence."""

import hashlib
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from stage_paths import required_path, workdir

MASTER = workdir()
HERE = MASTER / "EXPERIMENT_REGISTRY"
FREEZE = required_path("AI4LIFE_R2_FROZEN_PACKAGE", kind="directory")
SOURCE_CODE = FREEZE / "payload/repo"
if not SOURCE_CODE.is_dir() or not (FREEZE / "FROZEN_CANDIDATES.json").is_file():
    raise SystemExit(
        "Set AI4LIFE_R2_FROZEN_PACKAGE to the verified private R1 package root."
    )
sys.path.insert(0, str(SOURCE_CODE))
PRIVATE = HERE / "private"
PREREG = MASTER / "RESEARCH_PROTOCOLS/R2-SPARKOV-CHRONO-01.json"
os.umask(0o077)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)


def now():
    return datetime.now(UTC).isoformat()


def checkpoint(name, files, **details):
    atomic_json(
        HERE / (name + ".json"),
        {
            "checkpoint": name,
            "timestamp": now(),
            "protocol_sha256": digest(PREREG),
            "artifacts": {
                str(Path(path).relative_to(HERE)): digest(path) for path in files
            },
            **details,
        },
    )


def verify_checkpoint(name):
    metadata = read(HERE / (name + ".json"))
    if metadata["protocol_sha256"] != digest(PREREG):
        raise ValueError("Protocol hash mismatch")
    for relative_path, sha256 in metadata["artifacts"].items():
        path = (HERE / relative_path).resolve()
        if not path.is_relative_to(HERE) or digest(path) != sha256:
            raise ValueError("Artifact mismatch " + relative_path)
    return metadata
