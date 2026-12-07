"""Compatibility entry point for the historical shared dataset tooling.

The integrated KAN-36 producer owns this module once its manifest v3 lands.
R1 evaluation imports the frozen clock rules directly.
"""

from .legacy_training_data import (
    COMMON_COLUMNS,
    DATASETS,
    EPOCH,
    LABEL_COLUMN,
    MANIFEST_FILE,
    SHARED_FEATURES,
    SOURCE_FILES,
    SPARKOV_ID,
    SPARKOV_VALIDATION_MONTHS,
    SPLIT_FILES,
    SPLIT_NAMES,
    SPLIT_VERSION,
    TIME_COLUMN,
    load_training_splits,
    ulb_cuts,
    write_training_splits,
)

__all__ = [
    "COMMON_COLUMNS",
    "DATASETS",
    "EPOCH",
    "LABEL_COLUMN",
    "MANIFEST_FILE",
    "SHARED_FEATURES",
    "SOURCE_FILES",
    "SPARKOV_ID",
    "SPARKOV_VALIDATION_MONTHS",
    "SPLIT_FILES",
    "SPLIT_NAMES",
    "SPLIT_VERSION",
    "TIME_COLUMN",
    "load_training_splits",
    "ulb_cuts",
    "write_training_splits",
]
