import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from shutil import move

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from config import ml_checks as settings
from src.evaluation.plot_data import build_plot_data
from src.evaluation.quality import quality_metrics, require_quality, validate_policy
from src.models.model_gates import fit_models, run_two_gates
from src.preprocessing.data_checks import (
    LABEL_COLUMN,
    TIME_COLUMN,
    chronological_split,
    feature_matrix,
    normalize_labels,
    read_canonical_table,
    validate_transactions,
)
from src.preprocessing.split_exports import SPLIT_NAMES, read_split_export


def demo_datasets() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(41)
    datasets = {}
    for index, name in enumerate(settings.DEMO_WINDOWS):
        column = settings.SOURCE_LABEL_COLUMNS[name]
        time = np.arange(1000)
        fraud = (time + index) % 13 == 0
        raw = pd.DataFrame({column: fraud.astype(int)})
        datasets[name] = pd.DataFrame(
            {
                TIME_COLUMN: time,
                "amount": 30 + fraud * 80 + rng.normal(0, 4, len(time)),
                LABEL_COLUMN: normalize_labels(raw, name),
            }
        )
    return datasets


def read_project_snapshot(
    root: Path, relative: str, dataset: str
) -> tuple[pd.DataFrame, list[Path]]:
    """Read a KAN-36 export, one normalized table, or a directory of Parquet shards."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"snapshot path must be under {root}: {relative}")
    is_export = path.is_dir() and (path / "manifest.json").is_file()
    if is_export:
        files = [
            path / "manifest.json",
            *(path / f"{name}.csv" for name in SPLIT_NAMES),
        ]
    else:
        files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files or any(not file.is_file() for file in files):
        raise ValueError(f"missing snapshot CSV or Parquet files: {relative}")
    if any(not file.resolve().is_relative_to(root) for file in files):
        raise ValueError(f"snapshot shard must be under {root}: {relative}")
    if is_export:
        parts, manifest = read_split_export(path)
        if manifest["dataset"] != dataset:
            raise ValueError(
                f"split export identifies {manifest['dataset']!r}, expected {dataset!r}"
            )
        cutoffs = manifest["cutoffs_seconds"]
        train_cutoff, validation_cutoff, as_of = settings.PROJECT_WINDOWS[dataset]
        if (train_cutoff, validation_cutoff) != (cutoffs["val"], cutoffs["test"]):
            raise ValueError(
                f"{dataset}: project windows must preserve the exported split cutoffs"
            )
        if as_of <= manifest["splits"]["test"]["last_time_seconds"]:
            raise ValueError(
                f"{dataset}: evaluation cutoff must include the entire exported test split"
            )
        frame = pd.concat(parts.values(), ignore_index=True)
        frame[LABEL_COLUMN] = frame[LABEL_COLUMN].map(
            {0: settings.LABELS["legitimate"], 1: settings.LABELS["fraud"]}
        )
    else:
        frame = pd.concat(
            [read_canonical_table(file) for file in files], ignore_index=True
        )
    return frame, files


def load_project_data(data_dir: Path) -> tuple[dict, dict]:
    expected = set(settings.PROJECT_INPUTS)
    if not expected or not settings.SHARED_FEATURES or settings.PROJECT_POLICY is None:
        raise ValueError(
            "fill in PROJECT_INPUTS, SHARED_FEATURES and PROJECT_POLICY for real data"
        )
    if expected - settings.SOURCE_LABEL_COLUMNS.keys():
        raise ValueError(
            f"unknown dataset in PROJECT_INPUTS: {sorted(expected - settings.SOURCE_LABEL_COLUMNS.keys())}"
        )
    if (
        set(settings.PROJECT_WINDOWS) != expected
        or set(settings.SOURCE_TIMESTAMPS) != expected
    ):
        raise ValueError(
            "document timestamps and cutoff windows for each selected dataset"
        )
    if set(settings.PROJECT_LABEL_DELAY_SECONDS) != expected:
        raise ValueError("configure the approved label delay for each selected dataset")
    if any(
        not description.strip() for description in settings.SOURCE_TIMESTAMPS.values()
    ):
        raise ValueError("each source timestamp needs a description")
    if settings.UNKNOWN_LABEL_POLICY != "reject":
        raise ValueError(
            "approve an unknown-label policy; this example implements 'reject'"
        )

    root = data_dir.resolve()
    data = {}
    fingerprints = {}
    for name, relative in settings.PROJECT_INPUTS.items():
        data[name], files = read_project_snapshot(root, relative, name)
        fingerprints[name] = {}
        for path in files:
            with path.open("rb") as stream:
                fingerprints[name][path.relative_to(root).as_posix()] = (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                )
    return data, fingerprints


def split_all(
    datasets: dict, features: list[str], windows: dict, label_delays: dict[str, int]
) -> dict:
    splits = {}
    for name, frame in datasets.items():
        try:
            validate_transactions(frame, features)
            splits[name] = chronological_split(
                frame, windows[name], label_delay_seconds=label_delays[name]
            )
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return splits


def evaluate_window(
    splits: dict,
    window: str,
    models: tuple,
    features: list[str],
    policy,
    *,
    plot_data: dict | None = None,
) -> dict:
    reports = {}
    for name, parts in splits.items():
        frame = parts[window]
        decisions = run_two_gates(models, feature_matrix(frame, features), policy)
        try:
            reports[name] = quality_metrics(frame, decisions, policy.alert_budget)
            if plot_data is not None:
                plot_data[name] = build_plot_data(
                    frame,
                    decisions,
                    network_threshold=policy.network_threshold,
                    k_used=reports[name]["k_used"],
                )
        except ValueError as error:
            raise ValueError(f"{name} {window}: {error}") from error
    return reports


def save_verified_bundle(
    output: Path,
    models: tuple,
    sample: pd.DataFrame,
    policy,
    report: dict,
    *,
    plot_data: dict | None = None,
):
    """Write a candidate bundle only after testing the serialized models."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError(f"choose a fresh output directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        bundle = Path(directory) / "candidate"
        bundle.mkdir()
        model_file = bundle / "models.joblib"
        joblib.dump(models, model_file)

        reloaded = joblib.load(model_file)
        assert_frame_equal(
            run_two_gates(models, sample, policy),
            run_two_gates(reloaded, sample, policy),
        )

        installed = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        )
        (bundle / "requirements-resolved.txt").write_text(installed, encoding="utf-8")
        (bundle / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        if plot_data is not None:
            (bundle / "plot-data.json").write_text(
                json.dumps(plot_data, allow_nan=False) + "\n", encoding="utf-8"
            )
        move(bundle, output)


def deliver_model(
    *,
    data_dir: Path | None,
    output_dir: Path,
    code_version: str,
    include_plot_data: bool = False,
) -> None:
    if data_dir is None:
        data, fingerprints = demo_datasets(), {}
        features, windows, policy = (
            settings.DEMO_FEATURES,
            settings.DEMO_WINDOWS,
            settings.DEMO_POLICY,
        )
        label_delays = dict.fromkeys(data, 0)
    else:
        data, fingerprints = load_project_data(data_dir)
        features, windows, policy = (
            settings.SHARED_FEATURES,
            settings.PROJECT_WINDOWS,
            settings.PROJECT_POLICY,
        )
        label_delays = settings.PROJECT_LABEL_DELAY_SECONDS

    validate_policy(policy)
    splits = split_all(data, features, windows, label_delays)
    train = pd.concat([parts["train"] for parts in splits.values()], ignore_index=True)
    models = fit_models(feature_matrix(train, features), train[LABEL_COLUMN])

    windows_to_evaluate = ("validation", "holdout")
    plot_data = {window: {} for window in windows_to_evaluate} if include_plot_data else None
    report = {
        "profile": "tutorial-demo" if data_dir is None else "project",
        "code_version": code_version,
        "python_version": platform.python_version(),
        "source_timestamps": {} if data_dir is None else settings.SOURCE_TIMESTAMPS,
        "dataset_sha256": fingerprints,
        "features": features,
        "labels": settings.LABELS,
        "windows": windows,
        "label_delay_seconds": label_delays,
        "policy": asdict(policy),
        **{
            window: evaluate_window(
                splits,
                window,
                models,
                features,
                policy,
                plot_data=None if plot_data is None else plot_data[window],
            )
            for window in windows_to_evaluate
        },
    }
    print(json.dumps(report, indent=2), flush=True)
    require_quality(report["holdout"], policy)

    validation = next(iter(splits.values()))["validation"]
    sample = feature_matrix(validation, features)
    save_verified_bundle(output_dir, models, sample, policy, report, plot_data=plot_data)
