"""Create input-free R2 protocol bindings in a newly authorized local workspace."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
PROTOCOLS = {
    "R2-SPARKOV-CHRONO-01.json": ("R2-000-REGISTERED.json", "sha256"),
    "R2-SPARKOV-CATEGORY-02.json": ("R2-025-STRESS-REGISTERED.json", "protocol_sha256"),
    "R2-SPARKOV-WEAK-03.json": ("R2-040-WEAK-REGISTERED.json", "protocol_sha256"),
}


def initialize(destination):
    if os.environ.get("AI4LIFE_R2_AUTHORIZED") != "1":
        raise SystemExit(
            "Initialize only with explicit authorization and AI4LIFE_R2_AUTHORIZED=1."
        )
    target = Path(destination).expanduser().resolve()
    if target.is_relative_to(SOURCE):
        raise SystemExit("Use a private output directory outside the review source.")
    probe = subprocess.run(
        ["git", "-C", str(target.parent), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        check=False,
        text=True,
    )
    if probe.returncode == 0 and probe.stdout.strip() == "true":
        raise SystemExit("Use a private output directory outside the Git checkout.")
    target.mkdir(mode=0o700)
    os.umask(0o077)
    for path in (
        "EXPERIMENT_REGISTRY/private",
        "RESEARCH_PROTOCOLS",
        "IEEE_PILOT/private",
    ):
        (target / path).mkdir(parents=True)
    for protocol, (binding, pin_key) in PROTOCOLS.items():
        original = SOURCE / "RESEARCH_PROTOCOLS" / protocol
        copy = target / "RESEARCH_PROTOCOLS" / protocol
        shutil.copyfile(original, copy)
        metadata = {
            "kind": "local_protocol_copy_binding",
            "protocol": protocol,
            "bound_at": datetime.now(UTC).isoformat(),
            pin_key: hashlib.sha256(copy.read_bytes()).hexdigest(),
        }
        (target / "EXPERIMENT_REGISTRY" / binding).write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
    shutil.copyfile(
        SOURCE / "IEEE_PILOT/protocol.json", target / "IEEE_PILOT/protocol.json"
    )
    (target / ".ai4life-r2-workspace").write_text(
        "Authorized local workdir layout v1\n",
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workspace", help="A new private directory outside the repository"
    )
    args = parser.parse_args()
    print(initialize(args.workspace))
