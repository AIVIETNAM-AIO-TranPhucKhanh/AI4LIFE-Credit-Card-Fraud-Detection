"""Index an audited local release and support subsequent read-only hash checks."""

import argparse
import json
from pathlib import Path

from research.optimization.common import ROOT, save
from research.optimization.preservation import digest


def run(verify=False):
    index = ROOT / "EVIDENCE_INDEX.json"
    if verify:
        files = json.loads(index.read_text(encoding="utf-8"))["files"]
        for name, item in files.items():
            if digest(Path(name)) != item:
                raise ValueError(f"Checksum mismatch: {name}")
        print(f"Matched all {len(files)} file digests")
        return
    paths = {p for p in ROOT.rglob("*") if p.is_file() and p != index}
    paths.update(p for p in Path("research/optimization").iterdir() if p.is_file())
    paths.update(
        p for p in Path("research/notebooks").glob("*.ipynb") if int(p.name[:2]) >= 9
    )
    paths.update(
        map(
            Path,
            [
                "src/models/calibration.py",
                "src/models/masked_lstm.py",
                "tests/test_optimization_protocol.py",
                "config/optimization-r1.json",
                "config/optimization-grid-r1.json",
                "config/finalization.json",
                "config/core-models.json",
                "requirements-research.txt",
                "requirements-optimization.txt",
                "experiments/finalization/verification/EVIDENCE_INDEX.json",
                "experiments/finalization/original-preservation-before.json",
            ],
        )
    )
    save(
        index,
        {
            "release": "v0.2.0-research.1",
            "scope": "local development; paths relative to worktree unless absolute",
            "algorithm": "SHA-256",
            "files": {str(p): digest(p) for p in sorted(paths)},
        },
    )
    run(verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
