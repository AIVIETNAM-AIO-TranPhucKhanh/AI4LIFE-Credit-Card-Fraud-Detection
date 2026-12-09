"""Shared paths and immutable experiment output."""

import json
import os
from pathlib import Path

import numpy as np

from scripts.benchmark_development import PROFILES, load_cohorts
from src.training.core import write_new_json

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(
    os.getenv("AI4LIFE_RESEARCH_RUN", REPO_ROOT / "experiments/optimization-r1")
)
HISTORICAL_REPO = Path(os.getenv("AI4LIFE_HISTORICAL_REPO", REPO_ROOT))
OLD = HISTORICAL_REPO / "experiments/finalization/final-dev01"
BASE = json.loads((REPO_ROOT / "config/finalization.json").read_text(encoding="utf-8"))
CONFIG = REPO_ROOT / "config/optimization-r1.json"
BASELINE_REGISTRY = Path(
    os.getenv(
        "AI4LIFE_R1_BASELINE_REGISTRY",
        HISTORICAL_REPO / "artifacts/core-v0.1.1/registry",
    )
)
_SOURCE_ENV = {
    "ulb": "AI4LIFE_ULB_DEVELOPMENT_SOURCE",
    "sparkov": "AI4LIFE_SPARKOV_TRAIN_SOURCE",
    "ieee-cis": "AI4LIFE_IEEE_DEVELOPMENT_SOURCE",
}


def source_path(dataset):
    variable = _SOURCE_ENV[dataset]
    value = os.getenv(variable)
    if not value:
        raise ValueError(f"Set {variable} to an authorized historical source")
    return Path(value)


def cohorts(profile):
    return load_cohorts(profile, source_path(PROFILES[profile][0]), BASE)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_json(path, data)


def cut(clock, fraction):
    clock = np.asarray(clock)
    if len(clock) < 2 or (clock[1:] < clock[:-1]).any():
        raise ValueError("Clock must be sorted")
    return int(clock.searchsorted(clock[int(len(clock) * fraction)], side="left"))
