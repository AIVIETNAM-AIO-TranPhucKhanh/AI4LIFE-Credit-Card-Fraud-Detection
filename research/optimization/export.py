"""Export the recorded trials without refitting models or opening any source rows."""

import json

import pandas as pd

from research.optimization.common import OLD, PROFILES, ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export():
    tables = {}

    def append(table, keys, values):
        tables.setdefault(table, []).append({**keys, **values})

    def rank(profile, model, track, r):
        row = {k: v for k, v in r.items() if isinstance(v, (float, int))}
        for budget, metrics in r["budgets"].items():
            row.update({f"{key}@{budget}": val for key, val in metrics.items()})
        append("leaderboard", {"profile": profile, "model": model, "track": track}, row)

    prior = pd.read_csv(OLD / "metrics.csv")
    for profile in PROFILES:
        dec = ROOT / "decisions" / profile
        for model, result in read(dec / "summary.json").items():
            key = {"profile": profile, "model": model}
            rank(profile, model, "development", result["ranking"])
            for method, metrics in result["calibration"].items():
                keys = {**key, "method": method}
                if method == "identity" and (
                    model in ("autoencoder", "isolation_forest") or "+" in model
                ):
                    semantics = (
                        "uncalibrated priority; probability losses descriptive only"
                    )
                else:
                    semantics = (
                        "retrospective probability estimate"
                        if method != "identity"
                        else "raw supervised estimate"
                    )
                append(
                    "calibration",
                    keys,
                    {k: v for k, v in metrics.items() if k not in ("bins", "policies")}
                    | {"semantics": semantics},
                )
                for row in metrics["bins"]:
                    append("reliability", keys, row)
                for budget, row in metrics["policies"].items():
                    append("policies", keys, {"budget": budget, **row})
            for group, row in result["subgroups"].items():
                append("subgroups", key, {"group": group, **row})
        for row in read(ROOT / "diagnostics" / profile / "trials.json"):
            append(
                "ablations",
                {},
                {k: v for k, v in row.items() if not isinstance(v, (dict, list))},
            )
        for row in read(ROOT / "forward-grid" / profile / "all.json"):
            append("forward-grid", {}, row)
        for name, result in read(OLD / profile / "frozen-replay.json").items():
            rank(profile, name, "v0.1.1-frozen", result)
        rank(
            profile,
            "catboost",
            "frozen-settings-refit",
            read(ROOT / "controls" / profile / "catboost.json"),
        )
        for name, row in read(dec / "latency.json").items():
            append("latency", {"profile": profile, "path": name}, row)
        port = read(ROOT / "serving.json")[profile]
        for name, row in port["latency_ms"].items():
            append("latency", {"profile": profile, "path": name}, row)
        append(
            "latency",
            {"profile": profile, "path": "loopback_single"},
            dict(zip(("p50", "p95", "p99"), port["http_loopback_ms"], strict=True)),
        )
        for row in prior[
            (prior.profile == profile) & (prior.source == "models")
        ].to_dict("records"):
            meta = read(OLD / profile / "comparison.json")["models"][row["model"]]
            bundle = next(
                (OLD / "registry").glob(f"*/{meta['model_version']}/estimator.joblib")
            )
            append(
                "resources",
                {"profile": profile, "model": row["model"]},
                {
                    k: row[k]
                    for k in ("fit_seconds", "fit_cpu_seconds", "peak_worker_mib")
                }
                | {"estimator_bytes": bundle.stat().st_size},
            )
    for name, metrics in read(ROOT / "sequence" / "summary.json")["models"].items():
        rank("sparkov-history", name, "sequence", metrics)
    rank("sparkov-history", "lstm8", "sequence", read(ROOT / "lstm" / "summary.json"))
    out = ROOT / "tables"
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    return out


if __name__ == "__main__":
    export()
