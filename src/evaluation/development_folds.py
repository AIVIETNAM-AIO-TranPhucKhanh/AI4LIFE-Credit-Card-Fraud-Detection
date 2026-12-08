"""Dataset-specific folds for the team development contract."""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

DAY = 86_400
_TEMPORAL = {"sparkov", "ieee-cis", "ulb"}


@dataclass(frozen=True)
class Fold:
    name: str
    fit: np.ndarray
    validation: np.ndarray
    evaluation: np.ndarray
    boundaries: dict
    issue: str | None


def _class_issue(frame, **parts):
    lacking = [
        name
        for name, ids in parts.items()
        if frame["is_fraud"].iloc[ids].nunique() != 2
    ]
    return "Both classes required in " + ", ".join(lacking) if lacking else None


def _chronological(frame, dataset, *, end, as_of, development_end, ulb_hours, ulb_gap):
    if (
        type(end) is not int
        or type(as_of) is not int
        or type(ulb_hours) is not int
        or ulb_hours <= 0
        or type(ulb_gap) is not int
        or ulb_gap < 0
        or type(development_end) not in (float, int)
        or end > development_end
    ):
        raise ValueError(
            "Supply explicit evaluation end and label as-of within the development protocol"
        )
    window = ulb_hours * 3600 if dataset == "ulb" else 7 * DAY
    delay = ulb_gap if dataset == "ulb" else 7 * DAY
    if dataset == "ulb" and end > DAY:
        raise ValueError("ULB development folds must be confined to day one")
    time = frame["time_seconds"].to_numpy(dtype=float)
    if not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) < 0):
        raise ValueError("Chronological development folds need an ordered event clock")
    folds = []
    for index in range(4):
        start = end - (4 - index) * window
        stop = start + window
        eligible = start - delay
        validation_start = eligible - window
        fit = np.flatnonzero(time < validation_start)
        validation = np.flatnonzero((time >= validation_start) & (time < eligible))
        eval_ids = np.flatnonzero((time >= start) & (time < stop))
        issue = _class_issue(frame, fit=fit, validation=validation, evaluation=eval_ids)
        if stop + delay > as_of:
            issue = "Full evaluation window is not label-mature at the simulated as-of"
        elif start < time[0]:
            issue = "Evaluation window begins before observed development"
        folds.append(
            Fold(
                f"development-{index + 1}",
                fit,
                validation,
                eval_ids,
                {
                    "validation_start": validation_start,
                    "eligible_before": eligible,
                    "evaluation_start": start,
                    "evaluation_end_exclusive": stop,
                    "simulated_label_delay_seconds": delay,
                    "simulated_as_of": as_of,
                },
                issue,
            )
        )
    return folds


def _stratified(frame, seed):
    ordered = np.argsort(frame["transaction_id"].to_numpy(dtype=str), kind="stable")
    labels = frame["is_fraud"].to_numpy()[ordered]
    empty = np.array([], dtype=int)
    if np.bincount(labels.astype(int), minlength=2).min() < 4:
        return [
            Fold(
                f"development-{i}",
                empty,
                empty,
                empty,
                {},
                "Four strata require at least four rows of each class",
            )
            for i in range(1, 5)
        ]
    folds = []
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    for index, (outer_fit, eval_ids) in enumerate(cv.split(ordered, labels), start=1):
        try:
            fit, validation = train_test_split(
                outer_fit, test_size=0.25, random_state=seed, stratify=labels[outer_fit]
            )
        except ValueError:
            fit, validation = outer_fit, empty
        fit, validation, evaluation = (
            ordered[fit],
            ordered[validation],
            ordered[eval_ids],
        )
        folds.append(
            Fold(
                f"development-{index}",
                fit,
                validation,
                evaluation,
                {"method": "stratified", "simulated_label_delay_seconds": None},
                _class_issue(
                    frame, fit=fit, validation=validation, evaluation=evaluation
                ),
            )
        )
    return folds


def plan_development_folds(
    frame,
    dataset,
    *,
    seed,
    end=None,
    as_of=None,
    development_end=None,
    ulb_hours=3,
    ulb_gap=0,
):
    if dataset in _TEMPORAL:
        return _chronological(
            frame,
            dataset,
            end=end,
            as_of=as_of,
            development_end=development_end,
            ulb_hours=ulb_hours,
            ulb_gap=ulb_gap,
        )
    if dataset == "s6e11":
        if end is not None or as_of is not None:
            raise ValueError("S6E11 has no full event clock or temporal maturity")
        return _stratified(frame, seed)
    raise ValueError(
        "CardHistory needs a separately authorized, audited entity-aware protocol"
    )
