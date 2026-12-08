"""Resolve caller-authorized local paths for the archived R2 runners."""

import os
from pathlib import Path


def required_path(name, *, kind):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} to an explicitly authorized local {kind}.")
    path = Path(value).expanduser().resolve(strict=True)
    if kind == "file" and not path.is_file():
        raise SystemExit(f"{name} must be a file.")
    if kind == "directory" and not path.is_dir():
        raise SystemExit(f"{name} must be a directory.")
    return path


def workdir():
    if os.environ.get("AI4LIFE_R2_AUTHORIZED") != "1":
        raise SystemExit(
            "R2 reproduction requires explicit authorization and AI4LIFE_R2_AUTHORIZED=1."
        )
    path = required_path("AI4LIFE_R2_WORKDIR", kind="directory")
    if not (path / ".ai4life-r2-workspace").is_file():
        raise SystemExit(
            "Use initialize_workspace.py to create a separate private R2 workspace."
        )
    return path
