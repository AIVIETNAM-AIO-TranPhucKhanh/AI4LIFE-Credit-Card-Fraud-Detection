"""Run a predeclared, bounded team development ablation outside the Git checkout."""

import argparse
import json
from pathlib import Path

from src.evaluation.team_experiment import run_development
from src.preprocessing.team_catalog import TEAM_PROTOCOLS, TeamDevelopmentCatalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output.resolve()
    repo = Path(__file__).resolve().parents[1]
    if output.is_relative_to(repo) or any(
        (path / ".git").exists() for path in output.parents
    ):
        parser.error("Output must be outside Git working trees and frozen artifacts")
    allowed = {"dataset", "manifest", "manifest_sha256", "protocol", "evaluation"}
    if set(config) != allowed or config["dataset"] not in TEAM_PROTOCOLS:
        parser.error(
            "Expected a predeclared team manifest and evaluation configuration"
        )
    catalog = TeamDevelopmentCatalog(
        config["manifest"],
        config["manifest_sha256"],
        config["dataset"],
        protocol=config["protocol"],
    )
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    report, scores = run_development(catalog, **config["evaluation"])
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if not scores.empty:
        scores.to_csv(output / "development-scores.csv", index=False)


if __name__ == "__main__":
    main()
