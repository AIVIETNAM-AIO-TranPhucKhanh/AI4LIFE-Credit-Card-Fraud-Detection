"""Train a development-only GRU or score an unlabelled Sparkov request locally."""

import argparse
import hashlib
import hmac
import json
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.benchmark_development import (
    METRIC_CONTEXT,
    _peak_mib,
    _timing,
    cut_indices,
)
from src.evaluation.core import evaluate, select_threshold
from src.features.native import RAW_FIELDS, transaction_ids
from src.models.sparkov_sequence import SparkovGRU, sequence_features
from src.pipeline.inference import parse_json, record_frame
from src.preprocessing.development import load_development
from src.training.core import SCORE_SEMANTICS, environment, write_new_json


def load_bundle(root):
    contents = (root / "comparison.json").read_bytes()
    checksum = (root / "comparison.sha256").read_text(encoding="utf-8").strip()
    if not hmac.compare_digest(hashlib.sha256(contents).hexdigest(), checksum):
        raise ValueError("GRU metadata digest differs")
    metadata = json.loads(contents)
    threshold = metadata.get("threshold")
    if (
        metadata.get("feature_profile") != "sparkov-sequence-v1"
        or type(threshold) not in (float, int)
        or not 0 <= threshold <= math.nextafter(1.0, math.inf)
    ):
        raise ValueError("Incompatible GRU metadata")
    with (root / "sparkov-gru.joblib").open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != metadata["artifact_sha256"]:
            raise ValueError("GRU bundle digest differs")
        handle.seek(0)
        model = joblib.load(handle)
    return model, metadata


def score_bundle(root, request):
    model, metadata = load_bundle(root)
    if (
        not isinstance(request, dict)
        or set(request) - {"transaction", "history"}
        or not isinstance(request.get("transaction"), dict)
        or not isinstance(request.get("history", []), list)
        or len(request.get("history", [])) > 999
    ):
        raise ValueError("Expected one transaction and up to 999 earlier events")
    rows = [*request.get("history", []), request["transaction"]]
    risk = model.score_request(record_frame(rows, "sparkov"))
    return {
        "risk_score": risk,
        "review_alert": risk >= metadata["threshold"],
        "applied_threshold": metadata["threshold"],
        "score_semantics": SCORE_SEMANTICS,
        "feature_profile": "sparkov-sequence-v1",
    }


def run(source, root, config, sequence):
    root.mkdir(parents=True, exist_ok=False)
    train, valid, y_train, y_valid, manifest = load_development("sparkov", source)
    fields = RAW_FIELDS["sparkov"]
    a, b = cut_indices(train["trans_date_trans_time"].to_numpy(), config)
    n = len(train)
    raw = pd.concat([train[fields], valid[fields]], ignore_index=True)
    features, windows = sequence_features(raw, sequence["context_length"])
    manifest.update(
        feature_profile="sparkov-sequence-v1",
        inner_tune_start=str(train["trans_date_trans_time"].iat[a]),
        calibration_start=str(train["trans_date_trans_time"].iat[b]),
        fit_rows=a,
        tuning_rows=b - a,
        calibration_rows=n - b,
    )
    write_new_json(root / "manifest.json", manifest)
    trials = []
    for options in sequence["trials"]:
        start = perf_counter()
        model = SparkovGRU(config, options, sequence["context_length"])
        model.fit(features, windows, y_train, a)
        seconds = perf_counter() - start
        tune = model.scores(features.iloc[:b], windows, np.arange(a, b))
        trial = {
            "options": options,
            "inner_ap": float(average_precision_score(y_train[a:b], tune)),
            "fit_seconds": seconds,
        }
        write_new_json(root / f"trial-{len(trials)}.json", trial)
        print(trial, flush=True)
        trials.append(trial)

    best = max(trials, key=lambda x: x["inner_ap"])
    start = perf_counter()
    model = SparkovGRU(config, best["options"], sequence["context_length"])
    model.fit(features, windows, y_train, b)
    seconds = perf_counter() - start
    calibration = model.scores(features.iloc[:n], windows, np.arange(b, n))
    scores = model.scores(features, windows, np.arange(n, len(raw)))
    threshold = select_threshold(calibration, config["operating_budget"])
    amounts = valid["amt"].to_numpy()
    ids = np.asarray(transaction_ids("sparkov", valid[fields]))
    known = (windows[n:] >= 0).any(axis=1)
    branches = {
        key: evaluate(y_valid[mask], scores[mask], amounts[mask], ids[mask], threshold)
        for key, mask in {"cold_start": ~known, "with_history": known}.items()
    }
    evaluation = evaluate(y_valid, scores, amounts, ids, threshold)
    positives = y_valid == 1
    evaluation["fixed_fraud_amount_recall"] = float(
        amounts[positives & (scores >= threshold)].sum() / amounts[positives].sum()
    )

    path = root / "sparkov-gru.joblib"
    joblib.dump(model, path, compress=3)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        restored = joblib.load(handle)
    i = len(raw) - 1
    prior = windows[i][windows[i] >= 0]
    sample = raw.iloc[[*prior, i]]
    np.testing.assert_allclose(
        restored.score_request(sample), scores[-1], atol=1e-6, rtol=0
    )
    request_latency = _timing(lambda: restored.score_request(sample), 30)
    cold_latency = _timing(lambda: restored.score_request(sample.tail(1)), 30)
    summary = {
        **evaluation,
        "context": METRIC_CONTEXT,
        "feature_profile": "sparkov-sequence-v1",
        "score_semantics": SCORE_SEMANTICS,
        "cohorts": branches,
        "config": config,
        "sequence_config": sequence,
        "trials": trials,
        "selected_options": best["options"],
        "calibration_alerts": int((calibration >= threshold).sum()),
        "peak_process_mib": _peak_mib(),
        "fit_seconds": seconds,
        "request_latency": {**request_latency, "history_rows": len(prior)},
        "cold_start_request_latency": cold_latency,
        "artifact_sha256": digest,
        "environment": environment(("torch",)),
    }
    comparison = root / "comparison.json"
    write_new_json(comparison, summary)
    with (root / "comparison.sha256").open("x", encoding="utf-8") as checksum:
        checksum.write(hashlib.sha256(comparison.read_bytes()).hexdigest() + "\n")
    print(
        f"Sparkov GRU AP={evaluation['average_precision']:.6f}, refit={seconds:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--source", type=Path, required=True)
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--config", type=Path, default=Path("config/finalization.json"))
    train.add_argument(
        "--sequence-config", type=Path, default=Path("config/sparkov-sequence.json")
    )
    predict = modes.add_parser("predict")
    predict.add_argument("--bundle", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        run(
            args.source,
            args.run,
            json.loads(args.config.read_text(encoding="utf-8")),
            json.loads(args.sequence_config.read_text(encoding="utf-8")),
        )
    else:
        print(
            json.dumps(
                score_bundle(args.bundle, parse_json(args.input.read_bytes())), indent=2
            )
        )


if __name__ == "__main__":
    main()
