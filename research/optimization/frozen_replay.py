"""Re-score the 17 original frozen bundles on their exact development populations."""

import json

from research.optimization.common import (
    BASE,
    BASELINE_REGISTRY,
    OLD,
    PROFILES,
    ROOT,
    cohorts,
    save,
)
from scripts.benchmark_development import frozen_reference
from src.models.registry import Registry


def run():
    registry = Registry(BASELINE_REGISTRY)
    for profile, (ds, feature, _) in PROFILES.items():
        result = frozen_reference(registry, feature, ds, cohorts(profile), BASE)
        expected = json.loads(
            (OLD / profile / "frozen-replay.json").read_text(encoding="utf-8")
        )
        assert result == expected, profile
        save(ROOT / "audit" / ("frozen-" + profile + ".json"), result)


if __name__ == "__main__":
    run()
