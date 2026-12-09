"""Measure warm loopback HTTP throughput on ordered, unlabelled synthetic events."""

import io
import os
import socket
import subprocess
import sys
from time import perf_counter

import httpx
import numpy as np
import pandas as pd

from research.optimization.common import ROOT, save
from scripts.smoke_research_serving import _wait, transactions


def run():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "AI4LIFE_REGISTRY": str(ROOT / "release-registry")}
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-access-log",
    ]
    output = {}
    with (
        (ROOT / "transport.log").open("x", encoding="utf-8") as log,
        subprocess.Popen(cmd, env=env, stdout=log, stderr=log) as proc,
    ):
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}") as api:
                _wait(api, proc)
                fixtures = transactions()
                for m in api.get("/models").json():
                    profile = m["feature_profile"]
                    ds = m["dataset"]
                    tr = fixtures[profile]["transaction"]
                    rows = []
                    for i in range(256):
                        if ds == "sparkov":
                            update = {
                                "trans_num": f"fixture-{i}",
                                "trans_date_trans_time": str(
                                    pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=i)
                                ),
                            }
                        elif ds == "ieee-cis":
                            update = {"TransactionID": 123 + i, "TransactionDT": 10 + i}
                        else:
                            update = {"Time": i}
                        rows.append(tr | update)
                    params = {"dataset": ds, "version": m["model_version"]}
                    history = "history" in fixtures[profile]
                    path = "/predict/csv" if history else "/predict/batch"
                    body = {"json": params | {"transactions": rows}}
                    if history:
                        buf = io.StringIO()
                        pd.DataFrame(rows).to_csv(buf, index=False)
                        body = {
                            "params": params | {"replay": "true"},
                            "content": buf.getvalue(),
                            "headers": {"Content-Type": "text/csv"},
                        }
                    samples = []
                    for i in range(32):
                        start = perf_counter()
                        r = api.post(path, **body)
                        r.raise_for_status()
                        elapsed = (perf_counter() - start) * 1000
                        assert len(r.json()) == len(rows)
                        if i:
                            samples.append(elapsed)
                    output[profile] = {
                        "path": path,
                        "rows_per_batch": 256,
                        "repeats": len(samples),
                        "ms_p50_p95_p99": np.percentile(samples, [50, 95, 99]).tolist(),
                        "rows_per_second": 256000 / np.mean(samples),
                    }
        finally:
            proc.terminate()
    save(ROOT / "transport.json", output)


if __name__ == "__main__":
    run()
