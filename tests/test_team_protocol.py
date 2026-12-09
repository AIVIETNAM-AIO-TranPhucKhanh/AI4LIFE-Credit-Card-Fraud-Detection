"""Synthetic checks of KAN-36 admission, dataset-specific folds and matched arms."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.development_folds import DAY, plan_development_folds
from src.evaluation.team_experiment import paired_ap, run_development
from src.features.team_ablation import feature_arms
from src.preprocessing.r1_protocol import R1_ULB_PROTOCOL, ulb_cuts
from src.preprocessing.team_catalog import TEAM_PROTOCOLS, TeamDevelopmentCatalog

_SOURCE = "a" * 64


def write_team_fixture(root, dataset, train, valid, cutoff=None):
    """Generate #12-like manifest bytes; never materialize its reserved split."""
    root.mkdir(parents=True, exist_ok=True)
    source = [
        {"path": f"raw/{dataset}/synthetic.csv", "size_bytes": 1, "sha256": _SOURCE}
    ]
    chron = dataset != "s6e11"
    method = (
        {"method": "chronological"}
        if chron
        else {
            "method": "stratified",
            "seed": 42,
            "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        }
    )
    if dataset == "ieee-cis":
        method["cumulative_row_fractions"] = [0.70, 0.85]
    origin = pd.Timestamp("2021-01-01")
    if dataset == "sparkov":
        method["cutoffs_local"] = {
            key: (origin + pd.Timedelta(seconds=value)).isoformat()
            for key, value in zip(("val", "test"), cutoff, strict=True)
        }
    items = {}
    for split, frame in (("train", train), ("val", valid)):
        path = root / f"{split}.csv"
        frame.to_csv(path, index=False)
        items[split] = {
            "role": "development",
            "file": path.name,
            "rows": len(frame),
            "frauds": int(frame.is_fraud.sum()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "first_time_seconds": int(frame.time_seconds.min()) if chron else None,
            "last_time_seconds": int(frame.time_seconds.max()) if chron else None,
        }
    items["test"] = {
        "role": "final_test",
        "file": "test.csv",
        "rows": 2,
        "frauds": 1,
        "sha256": "b" * 64,
        "first_time_seconds": cutoff[1] if chron else None,
        "last_time_seconds": cutoff[1] + 1 if chron else None,
    }
    document = {
        "dataset": dataset,
        "split_version": 3,
        "split_strategy": method,
        "source": {
            "files": source,
            "content_revision": hashlib.sha256(
                json.dumps(source, sort_keys=True).encode()
            ).hexdigest()[:16],
        },
        "features": {"numeric": ["amount"], "categorical": ["category"]},
        "time": {
            "kind": "relative" if chron else "unavailable",
            "origin": origin.isoformat(),
        },
        "cutoffs_seconds": dict(zip(("val", "test"), cutoff, strict=True))
        if chron
        else None,
        "splits": items,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def synthetic_frame(dataset, clocks, *, offset=0):
    n = len(clocks)
    rows = np.arange(offset, offset + n)
    prefix = f"ulb-{_SOURCE[:20]}-" if dataset == "ulb" else ""
    return pd.DataFrame(
        {
            "transaction_id": [f"{prefix}{row:05d}" for row in rows],
            "entity_id": [f"{row % 3:03d}" for row in rows],
            "time_seconds": clocks,
            "amount": (rows % 13 + 1).astype(float),
            "is_fraud": (rows % 2).astype("int8"),
            "category": ["001" if row % 2 else "NA" for row in rows],
        }
    )


@pytest.fixture
def ulb_manifest(tmp_path):
    return write_team_fixture(
        tmp_path / "team",
        "ulb",
        synthetic_frame("ulb", [0, 210], offset=0),
        synthetic_frame("ulb", [64800, 85000], offset=2),
        (64800, 86400),
    )


def admit(path, dataset="ulb"):
    return TeamDevelopmentCatalog(
        path,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        dataset,
        protocol=TEAM_PROTOCOLS[dataset],
    )


def test_team_v3_identity_preserves_r1_contract(ulb_manifest):
    catalog = admit(ulb_manifest)
    assert catalog.protocol != R1_ULB_PROTOCOL
    assert ulb_cuts(np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])) == (6, 8)
    train, val = catalog.read_pair()
    assert train.transaction_id.tolist() == [
        f"ulb-{_SOURCE[:20]}-00000",
        f"ulb-{_SOURCE[:20]}-00001",
    ]
    assert val.time_seconds.tolist() == [64800, 85000]
    assert train.category.tolist() == ["NA", "001"]


def test_unadmitted_split_or_manifest_cannot_open_split(ulb_manifest, monkeypatch):
    catalog = admit(ulb_manifest)
    monkeypatch.setattr(
        "src.preprocessing.team_catalog._regular_file",
        lambda *_: pytest.fail("opened path"),
    )
    for target in (
        "test",
        "holdout",
        "validation.csv",
        "../val",
        str(Path("/untrusted/val.csv")),
    ):
        with pytest.raises(ValueError, match="may be opened"):
            catalog.read(target)


@pytest.mark.parametrize(
    "damage", ["pin", "protocol", "source", "role", "renamed", "cutoffs"]
)
def test_team_manifest_rejects_incompatible_identity(ulb_manifest, damage):
    digest = hashlib.sha256(ulb_manifest.read_bytes()).hexdigest()
    document = json.loads(ulb_manifest.read_bytes())
    protocol = TEAM_PROTOCOLS["ulb"]
    if damage == "pin":
        digest = "0" * 64
    elif damage == "protocol":
        protocol = R1_ULB_PROTOCOL
    elif damage == "source":
        document["source"]["content_revision"] = "0" * 16
    elif damage == "role":
        document["splits"]["val"]["role"] = "final_test"
    elif damage == "renamed":
        document["splits"]["val"]["file"] = "renamed-holdout.csv"
    else:
        document["cutoffs_seconds"]["test"] = 85000
    if damage not in ("pin", "protocol"):
        ulb_manifest.write_text(json.dumps(document), encoding="utf-8")
        digest = hashlib.sha256(ulb_manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        TeamDevelopmentCatalog(ulb_manifest, digest, "ulb", protocol=protocol)


def test_checksum_fails_before_parser_and_symlinks_are_rejected(
    ulb_manifest, monkeypatch, make_symlink
):
    catalog = admit(ulb_manifest)
    validation = ulb_manifest.with_name("val.csv")
    validation.write_text(
        "changed bytes from a synthetic reserved marker", encoding="utf-8"
    )
    monkeypatch.setattr(
        "src.preprocessing.team_catalog.pd.read_csv",
        lambda *a, **k: pytest.fail("parsed before checksum"),
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        catalog.read("val")
    outside = validation.rename(validation.parent.parent / "outside.csv")
    make_symlink(validation, outside)
    # POSIX refuses the link in open(O_NOFOLLOW); Windows refuses it in a path check.
    with pytest.raises((OSError, ValueError)):
        catalog.read("val")


def test_sparkov_prior_only_behavior_includes_exact_window_start():
    frame = synthetic_frame("sparkov", [0, 0, 3600, 86400, DAY * 7, DAY * 7 + 1])
    frame["entity_id"] = "card"
    result = feature_arms(frame, "sparkov", ("amount",), ("category",))[
        "native_temporal_history"
    ]
    assert result["history_count_3600s"].tolist() == [0, 0, 2, 0, 0, 1]
    assert result["history_count_604800s"].tolist() == [0, 0, 2, 3, 4, 3]
    assert result["history_amount_3600s"].iat[2] == 3


def test_simulated_maturity_is_explicit_and_ulb_reports_infeasibility():
    frame = synthetic_frame("sparkov", np.arange(0, 55 * DAY, 3600))
    folds = plan_development_folds(
        frame,
        "sparkov",
        seed=42,
        end=55 * DAY,
        as_of=62 * DAY,
        development_end=55 * DAY,
    )
    assert all(f.issue is None for f in folds)
    assert [
        f.boundaries["evaluation_end_exclusive"] - f.boundaries["evaluation_start"]
        for f in folds
    ] == [7 * DAY] * 4
    assert all(
        f.boundaries["evaluation_start"] - f.boundaries["eligible_before"] == 7 * DAY
        for f in folds
    )
    assert len(folds[-1].fit) > len(folds[0].fit)
    immature = plan_development_folds(
        frame,
        "sparkov",
        seed=42,
        end=55 * DAY,
        as_of=61 * DAY,
        development_end=55 * DAY,
    )
    assert "label-mature" in immature[-1].issue
    ulb = synthetic_frame("ulb", [0, 1, 2])
    folds = plan_development_folds(
        ulb, "ulb", seed=42, end=DAY, as_of=DAY, development_end=DAY
    )
    assert all(f.issue is not None for f in folds)
    with pytest.raises(ValueError, match="day one"):
        plan_development_folds(
            ulb, "ulb", seed=42, end=2 * DAY, as_of=2 * DAY, development_end=2 * DAY
        )


@pytest.mark.parametrize("dataset", ["sparkov", "s6e11"])
def test_bounded_experiment_has_matched_cohorts_and_baselines(tmp_path, dataset):
    if dataset == "sparkov":
        cutoff = (40 * DAY, 55 * DAY)
        train = synthetic_frame(dataset, np.arange(0, cutoff[0], 12 * 3600))
        valid = synthetic_frame(
            dataset, np.arange(cutoff[0], cutoff[1], 12 * 3600), offset=len(train)
        )
        settings = {"end": cutoff[1], "as_of": cutoff[1] + 7 * DAY}
    else:
        cutoff, settings = None, {}
        train = synthetic_frame(dataset, [None] * 60)
        valid = synthetic_frame(dataset, [None] * 20, offset=len(train))
    path = write_team_fixture(tmp_path, dataset, train, valid, cutoff)
    report, scores = run_development(
        admit(path, dataset),
        seed=42,
        draws=8,
        block_rows=1 if dataset == "s6e11" else 3,
        **settings,
    )
    assert len(report["folds"]) == 4 and all(
        f["infeasible"] is None for f in report["folds"]
    )
    assert set(scores["model"]) == {"dummy", "logistic"}
    assert {"fold", "seed", "configuration_sha256", "cohort_sha256"} <= set(
        scores.columns
    )
    assert scores.groupby("fold")["cohort_sha256"].nunique().eq(1).all()
    assert report["evaluated_final_holdout"] is False
    if dataset == "s6e11":
        assert report["unavailable_arms"] == [
            "native_temporal",
            "native_temporal_history",
        ]
    else:
        assert len(report["paired_ap"]) == 3
    left = scores[scores.model.eq("dummy")]
    with pytest.raises(ValueError, match="identical"):
        paired_ap(left, left.iloc[1:], draws=2, block_rows=1, seed=1)


def test_paired_ap_preserves_temporal_order_and_training_identity(tmp_path):
    cutoff = (40 * DAY, 55 * DAY)
    train = synthetic_frame("sparkov", np.arange(0, cutoff[0], 12 * 3600))
    valid = synthetic_frame(
        "sparkov", np.arange(cutoff[0], cutoff[1], 12 * 3600), offset=len(train)
    )
    cat = admit(
        write_team_fixture(tmp_path, "sparkov", train, valid, cutoff), "sparkov"
    )
    _, rows = run_development(
        cat, seed=42, draws=4, block_rows=3, end=cutoff[1], as_of=cutoff[1] + 7 * DAY
    )
    a = rows[rows.model.eq("dummy")]
    b = rows[rows.model.eq("logistic") & rows.arm.eq("native")].copy()
    # A nontrivial ranking makes the block order visible in resampled AP.
    b["score"] = np.random.default_rng(12).random(len(b))
    settings = {"draws": 32, "block_rows": 3, "seed": 11}
    baseline = paired_ap(a, b, **settings)
    shuffled = paired_ap(a.sample(frac=1, random_state=2), b, **settings)
    assert shuffled == baseline
    with pytest.raises(ValueError, match="identical"):
        paired_ap(a, b.assign(partition_sha256="f" * 64), **settings)
    with pytest.raises(ValueError, match="partition"):
        paired_ap(a.drop(columns="partition_sha256"), b, **settings)
    with pytest.raises(ValueError, match="configuration"):
        mixed = b.copy()
        mixed.loc[mixed.index[:2], "configuration_sha256"] = "0" * 64
        paired_ap(a, mixed, **settings)
    with pytest.raises(ValueError, match="block"):
        paired_ap(a, b, draws=4, block_rows=len(a), seed=11)
