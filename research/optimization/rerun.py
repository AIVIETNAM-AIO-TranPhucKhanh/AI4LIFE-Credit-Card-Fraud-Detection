"""Re-run the offline research protocol in a fresh directory with bounded stage time."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ,
        "AI4LIFE_RESEARCH_RUN": str(output),
        "AI4LIFE_RESEARCH_NOTEBOOKS": str(output / "notebooks"),
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
    }
    shutil.copyfile("config/optimization-r1.json", output / "protocol.json")
    shutil.copyfile("config/optimization-grid-r1.json", output / "grid-protocol.json")

    def stage(name, *args):
        with (output / ("stage-" + "-".join([name, *args]) + ".log")).open(
            "x", encoding="utf-8"
        ) as log:
            subprocess.run(
                [sys.executable, "-m", "research.optimization." + name, *args],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1800,
                check=True,
            )

    for profile in ("ulb", "sparkov-cold", "sparkov-history", "ieee-cis"):
        for task in ("diagnostics", "decisions", "controls", "grid", "stress"):
            stage(task, profile)
    for profile in ("ulb", "ieee-cis"):
        stage("ae_stopping", profile)
    for task in (
        "sequence",
        "lstm",
        "imbalance",
        "reproduce",
        "lgb_curve",
        "frozen_replay",
        "overlap",
        "uncertainty",
        "verify_serving",
        "candidate_manifest",
        "transport",
        "preservation",
        "export",
        "notebooks",
    ):
        stage(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
