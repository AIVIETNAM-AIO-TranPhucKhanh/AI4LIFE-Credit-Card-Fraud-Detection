"""Record candidate identities without providing a holdout evaluation entry point."""

import json

from research.optimization.common import ROOT, save
from research.optimization.preservation import digest


def run():
    rows = []
    for path in sorted((ROOT / "release-registry").glob("*/*/metadata.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        assert digest(path.parent / "estimator.joblib") == m["artifact_sha256"]
        rows.append(
            {
                k: m[k]
                for k in [
                    "dataset",
                    "feature_profile",
                    "model_name",
                    "model_version",
                    "score_semantics",
                    "threshold",
                    "artifact_sha256",
                ]
            }
            | {
                "metadata_sha256": digest(path),
                "parent_version": m["training_config"]["parent_version"],
            }
        )
    assert len(rows) == 4
    save(
        ROOT / "holdout-candidates.json",
        {
            "state": "PENDING human authorization",
            "cohort_sha256": None,
            "boundaries": None,
            "label_maturity": None,
            "protocol_sha256": digest(ROOT / "protocol.json"),
            "candidates": rows,
        },
    )


if __name__ == "__main__":
    run()
