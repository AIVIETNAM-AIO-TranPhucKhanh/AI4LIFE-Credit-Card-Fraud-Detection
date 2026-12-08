"""Run a bounded chronological benchmark on the pinned development sources."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.api.app import create_app
from src.evaluation.core import evaluate, select_threshold
from src.features.native import (
    CATEGORICAL,
    RAW_FIELDS,
    SPARKOV_COLD_PROFILE,
    SPARKOV_HISTORY_PROFILE,
    FeatureSession,
    transaction_ids,
)
from src.models.registry import Registry
from src.models.research import build_candidate, fit_candidate
from src.models.scoring import risk_scores
from src.preprocessing.development import load_development, ulb_overlap
from src.training.core import (
    AMOUNT_FIELDS,
    SCORE_SEMANTICS,
    environment,
    write_new_json,
)

try:
    import resource
except ImportError:  # Windows has no resource module.
    resource = None

PROFILES = {
    "ulb": ("ulb", "ulb-native-v1", "Time"),
    "sparkov-cold": ("sparkov", SPARKOV_COLD_PROFILE, "trans_date_trans_time"),
    "sparkov-history": ("sparkov", SPARKOV_HISTORY_PROFILE, "trans_date_trans_time"),
    "ieee-cis": ("ieee-cis", "ieee-cis-native-v1", "TransactionDT"),
}
METRIC_CONTEXT = (
    "development validation after inner chronological model and threshold selection"
)


@dataclass
class Cohorts:
    train: object
    valid: object
    y_train: np.ndarray
    y_valid: np.ndarray
    amounts: np.ndarray
    ids: list
    fit_stop: int
    refit_stop: int
    tune_mask: np.ndarray
    manifest: dict
    request: dict


def cut_indices(clocks, config):
    """Take entire equal-clock groups, using an inclusive later partition."""
    a, b = [
        int(clocks.searchsorted(clocks[int(len(clocks) * config[key])], side="left"))
        for key in ("inner_fit_fraction", "refit_fraction")
    ]
    if not 0 < a < b < len(clocks):
        raise ValueError("Need three disjoint temporal blocks")
    return a, b


def _request(dataset, profile, raw):
    clock = PROFILES["sparkov-history"][2]
    target = raw.iloc[-1:]
    body = {
        "dataset": dataset,
        "transaction": json.loads(target.to_json(orient="records"))[0],
    }
    if profile == SPARKOV_HISTORY_PROFILE:
        prior = raw.loc[
            (raw[clock] < target[clock].iat[0])
            & (raw["cc_num"] == target["cc_num"].iat[0])
        ].tail(32)
        if prior.empty:
            raise ValueError("Latency sample needs earlier same-card activity")
        body["history"] = json.loads(prior.to_json(orient="records"))
    return body


def load_cohorts(profile_key, source, config):
    dataset, profile, clock = PROFILES[profile_key]
    train, valid, y_train, y_valid, manifest = load_development(dataset, source)
    a, b = cut_indices(train[clock].to_numpy(), config)
    mask = np.ones(b - a, dtype=bool)
    if dataset == "ulb":
        mask = ~ulb_overlap(train.iloc[:a], train.iloc[a:b])
    parts = {
        "inner_fit": y_train[:a],
        "inner_tune": y_train[a:b][mask],
        "calibration": y_train[b:],
        "validation": y_valid,
    }
    if any(np.unique(y).size != 2 for key, y in parts.items() if key != "calibration"):
        raise ValueError("Training and AP comparison blocks need both classes")
    manifest.update(
        benchmark_protocol=config["protocol"],
        feature_profile=profile,
        inner_tune_start=str(train[clock].iat[a]),
        calibration_start=str(train[clock].iat[b]),
        inner_tune_quarantined=int((~mask).sum()),
        blocks={
            key: {"rows": len(y), "fraud": int(y.sum())} for key, y in parts.items()
        },
    )
    fields = (
        [*RAW_FIELDS[dataset], "transaction_id"]
        if dataset == "ulb"
        else RAW_FIELDS[dataset]
    )
    session = FeatureSession(dataset, sparkov_history=profile != SPARKOV_COLD_PROFILE)
    request = _request(dataset, profile, valid[fields])
    return Cohorts(
        session.transform(train[fields]),
        session.transform(valid[fields]),
        y_train,
        y_valid,
        valid[AMOUNT_FIELDS[dataset]].to_numpy(),
        transaction_ids(dataset, valid[fields]),
        a,
        b,
        mask,
        manifest,
        request,
    )


def _windows_peak_bytes():
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    process = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize


def _peak_mib():
    if resource is None:
        return _windows_peak_bytes() / 1024**2
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def _cpu_seconds():
    if resource is None:
        times = os.times()
        return times.user + times.system
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _fit_worker(
    path, name, train, labels, scoring, categorical, config, options, final
):
    estimator = build_candidate(name, train, categorical, labels, config, options)
    with (
        warnings.catch_warnings(record=True) as captured,
        threadpool_limits(config["threads"]),
    ):
        warnings.simplefilter("always")
        start = perf_counter()
        before = _cpu_seconds()
        fit_candidate(name, estimator, train, labels)
        result = {
            "fit_seconds": perf_counter() - start,
            "fit_cpu_seconds": _cpu_seconds() - before,
            "scores": [risk_scores(estimator, batch) for batch in scoring],
            "fit_warnings": sorted({str(w.message) for w in captured}),
        }
    result["peak_worker_mib"] = _peak_mib()
    if final:
        result["estimator"] = estimator
        result["reference_rows"] = getattr(estimator, "reference_rows_", None)
    joblib.dump(result, path)


def fit_bounded(
    name, train, labels, scoring, categorical, config, options, *, final=False
):
    """Give each trial/refit an isolated, killable process with an equal deadline."""
    with tempfile.TemporaryDirectory(prefix="ai4life-fit-") as folder:
        path = Path(folder) / "result.joblib"
        worker = mp.get_context("spawn").Process(
            target=_fit_worker,
            args=(
                path,
                name,
                train,
                labels,
                scoring,
                categorical,
                config,
                options,
                final,
            ),
        )
        start = perf_counter()
        worker.start()
        worker.join(max(0, config["max_seconds_per_trial"] - (perf_counter() - start)))
        if worker.is_alive():
            worker.kill()
            worker.join()
            raise TimeoutError(f"{name} exceeded {config['max_seconds_per_trial']}s")
        if worker.exitcode:
            raise RuntimeError(f"{name} fit worker exited with code {worker.exitcode}")
        return {**joblib.load(path), "worker_wall_seconds": perf_counter() - start}


def _timing(fn, repeats, *, warmup=2):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        samples.append((perf_counter() - start) * 1000)
    return {
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "repeats": repeats,
    }


def estimator_latency(estimator, features):
    with threadpool_limits(1):
        single, batch = features.iloc[:1], features.iloc[:256]
        return {
            "single": _timing(lambda: risk_scores(estimator, single), 30),
            "batch_256": _timing(lambda: risk_scores(estimator, batch), 15),
        }


def api_latency(registry, request, version):
    body = {**request, "version": version}
    with threadpool_limits(1), TestClient(create_app(registry)) as client:

        def score():
            response = client.post("/predict", json=body)
            response.raise_for_status()
            return response.json()

        row = score()
        assert row["model_version"] == version
        timings = _timing(score, 30)
    return {
        **timings,
        "history_rows": len(body.get("history", [])),
        "scope": "warm in-process HTTP, JSON, registry, feature preparation and scoring",
    }


def _evaluate(data, scores, threshold, config, context):
    result = evaluate(data.y_valid, scores, data.amounts, data.ids, threshold)
    fraud = data.y_valid == 1
    total = np.abs(data.amounts[fraud]).sum()
    result["fixed_fraud_amount_recall"] = (
        float(np.abs(data.amounts[fraud & (scores >= threshold)]).sum() / total)
        if total
        else None
    )
    return {
        **result,
        "cohort": data.manifest.get("validation_cohort", "full"),
        "context": context,
        "operating_budget": config["operating_budget"],
    }


def frozen_reference(registry, profile, dataset, data, config):
    comparison = {}
    for meta in registry.list_models():
        if meta["feature_profile"] != profile:
            continue
        assert meta["data_fingerprint"] == data.manifest["source_sha256"]
        version = meta["model_version"]
        _, estimator = registry.load(dataset, version)
        with threadpool_limits(config["threads"]):
            scores = risk_scores(estimator, data.valid)
        result = _evaluate(
            data,
            scores,
            meta["threshold"],
            config,
            "v0.1.1 validation-selected threshold",
        )
        for key in (
            "rows",
            "fraud_cases",
            "average_precision",
            "roc_auc",
            "budgets",
            "n_alerts",
            "fp",
        ):
            assert result[key] == meta["evaluation"][key], (version, key)
        comparison[meta["model_name"]] = {
            "model_version": version,
            "artifact_sha256": meta["artifact_sha256"],
            **result,
        }
    if len(comparison) != (5 if dataset == "ieee-cis" else 4):
        raise ValueError("Incomplete frozen v0.1.1 profile")
    return comparison


def benchmark_family(name, options, registry, run, dataset, profile_key, data, config):
    _, profile, _ = PROFILES[profile_key]
    a, b = data.fit_stop, data.refit_stop
    categorical = CATEGORICAL[dataset]
    tuning = data.train.iloc[a:b].loc[data.tune_mask]
    trials = []
    for i, choice in enumerate(options):
        result = fit_bounded(
            name,
            data.train.iloc[:a],
            data.y_train[:a],
            [tuning],
            categorical,
            config,
            choice,
        )
        (scores,) = result.pop("scores")
        ap = float(average_precision_score(data.y_train[a:b][data.tune_mask], scores))
        trial = {"trial": i, "options": choice, "inner_ap": ap, **result}
        write_new_json(run / f"{name}-trial-{i}.json", trial)
        trials.append(trial)
    best = max(trials, key=lambda trial: (trial["inner_ap"], -trial["trial"]))
    result = fit_bounded(
        name,
        data.train.iloc[:b],
        data.y_train[:b],
        [data.train.iloc[b:], data.valid],
        categorical,
        config,
        best["options"],
        final=True,
    )
    calibration, scores = result.pop("scores")
    estimator = result.pop("estimator")
    threshold = select_threshold(calibration, config["operating_budget"])
    evaluation = _evaluate(data, scores, threshold, config, METRIC_CONTEXT)
    evaluation.update(
        calibration_alerts=int((calibration >= threshold).sum()),
        calibration_rows=len(calibration),
        selected_trial=best["trial"],
        estimator_latency=estimator_latency(estimator, data.valid),
        validation_scores_sha256=hashlib.sha256(
            scores.astype("<f8").tobytes()
        ).hexdigest(),
        validation_scores_rounded_8_sha256=hashlib.sha256(
            scores.round(8).astype("<f8").tobytes()
        ).hexdigest(),
        **result,
    )
    version = f"{run.parent.name}-{profile_key}-{name}"
    extras = {
        "lightgbm": ("lightgbm",),
        "xgboost": ("xgboost",),
        "autoencoder": ("torch",),
    }
    bundle = {
        "dataset": dataset,
        "feature_profile": profile,
        "schema_version": "1",
        "model_name": name,
        "model_version": version,
        "feature_names": list(data.train.columns),
        "raw_fields": RAW_FIELDS[dataset],
        "score_semantics": SCORE_SEMANTICS,
        "threshold": threshold,
        "evaluation": evaluation,
        "training_config": {**config, "selected_options": best["options"]},
        "data_fingerprint": data.manifest["source_sha256"],
        "environment": environment(extras.get(name, ())),
    }
    registry.publish(bundle, estimator)
    fresh = Registry(registry.root)
    meta, restored = fresh.load(dataset, version)
    with threadpool_limits(config["threads"]):
        restored_scores = risk_scores(restored, data.valid)
    np.testing.assert_allclose(restored_scores, scores, rtol=0, atol=1e-12)
    report = {
        **evaluation,
        "trials": trials,
        "model_version": version,
        "artifact_sha256": meta["artifact_sha256"],
        "api_latency": api_latency(fresh, data.request, version),
        "artifact_bytes": (registry.root / dataset / version / "estimator.joblib")
        .stat()
        .st_size,
    }
    write_new_json(run / f"{name}.json", report)
    print(
        f"{profile_key}/{name}: AP={evaluation['average_precision']:.6f}, "
        f"refit={result['fit_seconds']:.1f}s",
        flush=True,
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/finalization.json"))
    parser.add_argument("--frozen-registry", type=Path)
    parser.add_argument("--families", nargs="+")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    families = args.families or list(config["families"])
    if (
        len(families) != len(set(families))
        or not set(families) <= config["families"].keys()
    ):
        parser.error("Pass distinct names from the configured families")
    dataset, profile, _ = PROFILES[args.profile]
    run = args.run / args.profile
    run.mkdir(parents=True, exist_ok=False)
    write_new_json(run / "config.json", config)
    data = load_cohorts(args.profile, args.source, config)
    write_new_json(run / "manifest.json", data.manifest)
    print(f"{args.profile}: {data.manifest['blocks']}", flush=True)
    registry = Registry(args.run / "registry")
    results, failed = {}, {}
    for name in families:
        try:
            results[name] = benchmark_family(
                name,
                config["families"][name],
                registry,
                run,
                dataset,
                args.profile,
                data,
                config,
            )
        except (RuntimeError, TimeoutError) as exc:
            failed[name] = str(exc)
            write_new_json(run / f"{name}-failure.json", {"failure": str(exc)})
            print(f"{args.profile}/{name}: {exc}", file=sys.stderr, flush=True)
    frozen = {}
    if args.frozen_registry:
        frozen = frozen_reference(
            Registry(args.frozen_registry), profile, dataset, data, config
        )
        write_new_json(run / "frozen-replay.json", frozen)
    write_new_json(
        run / "comparison.json",
        {
            "profile": args.profile,
            "models": results,
            "failures": failed,
            "frozen_v011": frozen,
            "evaluation": METRIC_CONTEXT,
        },
    )
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
