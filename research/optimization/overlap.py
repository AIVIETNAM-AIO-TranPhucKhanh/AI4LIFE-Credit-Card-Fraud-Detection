"""Quantify repeated ULB predictors across disjoint calibration and policy intervals."""

import numpy as np

from research.optimization.common import ROOT, cut, save, source_path
from src.preprocessing.development import load_development, ulb_overlap


def run():
    tr, _, y, *_ = load_development("ulb", source_path("ulb"))
    a, b = cut(tr.Time, 0.85), cut(tr.Time, 0.925)
    report = {}
    for key, lo, hi in (("probability", a, b), ("policy", b, len(y))):
        repeated = ulb_overlap(tr.iloc[:lo], tr.iloc[lo:hi])
        report[key] = {
            "rows": hi - lo,
            "fraud": int(y[lo:hi].sum()),
            "prior_predictor_match": int(np.sum(repeated)),
            "positive_matches": int(np.sum(y[lo:hi][repeated])),
        }
    save(ROOT / "audit/ulb-calibration-overlap.json", report)


if __name__ == "__main__":
    run()
