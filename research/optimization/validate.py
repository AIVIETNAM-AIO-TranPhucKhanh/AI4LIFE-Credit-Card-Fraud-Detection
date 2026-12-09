"""Validate all decision counts, policy rates and package deliverables."""

import json
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from PIL import Image

from research.optimization.common import ROOT, save
from research.optimization.preservation import digest
from research.optimization.report import CANDIDATES


def run():
    tables = ROOT / "tables"
    board = pd.read_csv(tables / "leaderboard.csv")
    policies = pd.read_csv(tables / "policies.csv")

    def read(name):
        return json.loads((ROOT / name).read_text(encoding="utf-8"))

    assert len(board) == 78 and len(policies) == 735
    assert board.groupby(["profile", "track", "model"]).size().max() == 1
    checks = []
    for p, n in CANDIDATES.items():
        man = read(f"decisions/{p}/manifest.json")
        q = policies[policies.profile == p]
        assert (q.tp + q.fn == man["validation_fraud"]).all()
        assert (q.tp + q.fp + q.fn + q.tn == man["validation_rows"]).all()
        np.testing.assert_allclose((q.tp + q.fp) / man["validation_rows"], q.rate)
        np.testing.assert_allclose(q.fp / (q.tn + q.fp), q.fpr)
        for (_, _), frame in q.groupby(["model", "method"]):
            assert frame.sort_values("budget").rate.is_monotonic_increasing
        for model, result in read(f"decisions/{p}/summary.json").items():
            for cal in result["calibration"].values():
                assert sum(b["n"] for b in cal["bins"]) == man["validation_rows"]
        model = next(
            x
            for x in read("holdout-candidates.json")["candidates"]
            if x["feature_profile"] == man["feature_profile"]
        )
        meta = (
            ROOT
            / "release-registry"
            / man["dataset"]
            / model["model_version"]
            / "metadata.json"
        )
        assert model["metadata_sha256"] == digest(meta)
        assert model["artifact_sha256"] == digest(meta.with_name("estimator.joblib"))
        assert (
            model["threshold"]
            == read(f"decisions/{p}/{n}.json")["calibration"]["platt"]["policies"][
                "0.005"
            ]["threshold"]
        )
        checks.append(p)
    # Verify notebooks, PNG payloads and local document links before sealing the index.
    notebooks = {}
    for path in Path("research/notebooks").glob("*.ipynb"):
        if int(path.name[:2]) < 9:
            continue
        doc = nbformat.read(path, as_version=4)
        nbformat.validate(doc)
        outs = [o for c in doc.cells if c.cell_type == "code" for o in c.outputs]
        assert not any(o.output_type == "error" for o in outs)
        assert any("image/png" in o.get("data", {}) for o in outs)
        notebooks[path.name] = len(outs)
    assert len(notebooks) == 5
    plots = {}
    for path in (ROOT / "figures").glob("*.png"):
        with Image.open(path) as img:
            img.verify()
            plots[path.name] = img.size
    assert len(plots) == 5
    for path in [
        *Path("research/optimization").glob("*.md"),
        *ROOT.glob("*.md"),
        *(ROOT / "model-cards").glob("*.md"),
    ]:
        for target in re.findall(r"\]\(([^\s)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith("https://") or target.endswith("EVIDENCE_INDEX.json"):
                continue
            assert (path.parent / target).exists(), (path, target)
    save(
        ROOT / "audit/package-validation.json",
        {
            "profiles": checks,
            "policy_rows_checked": len(policies),
            "leaderboard_rows": len(board),
            "notebook_outputs": notebooks,
            "png_sizes": plots,
            "relative_links": "pass except index checked after seal",
        },
    )


if __name__ == "__main__":
    run()
