# AI4LIFE Core Engine v0.1.1

Local remediation of the independent audit of `87b903d1a19c8cde8ae9dfd1a7a105e729a9be7e`. Evidence uses development data and the same model configurations as v0.1. The new Sparkov cold profile intentionally uses seven transaction-level predictors and the same four candidate algorithms. Candidates and thresholds are selected on validation. The original Git branch, model artifacts, and experiment reports are preserved.

## Sparkov scoring contract

| Entry point | Profile | History presented to the model |
| --- | --- | --- |
| Single request without history, JSON batch, CSV batch | `sparkov-cold-v1` | Seven contemporaneous features. Batch membership and order do not affect a row's score. |
| Single request with earlier events of the target card | `sparkov-history-v2` | Events provided with the request. They must be chronologically ordered, have unique IDs, and be strictly earlier than the target. |
| Chronological replay | `sparkov-history-v2` | All earlier events in the supplied stream. Equal timestamps share a feature snapshot. A replay can begin with an empty history. |

The first two model families have separate registry defaults and thresholds. An explicit Sparkov bundle must match the request mode. The API supports up to 999 history rows plus one target and caps the body at 2 MiB. Scoring retains no state between requests. Full-stream validation includes train history. A shorter API replay or partial history yields a different feature context, especially for lifetime counts and merchant familiarity. Sparkov request-scoped history contains identifiers in memory only. No account history is persisted.

Window totals are accumulated exactly over the parsed binary64 amounts. Rounding occurs when producing the feature value. That preserves remaining small amounts after large events expire and removes evaluation-order effects for equal-time inputs. The amount ratio is formed before rounding the historical mean. Feature-level comparisons use the independent integer-cents oracle over the full official development stream.

IEEE-CIS uses the same treatment of literal category tokens in training and CSV inference. The dashboard shows the exact applied threshold in the decision panel. Configured fractional alert budgets use decimal floor arithmetic. Both original metric budgets remain 0.5% and 1%.

## Source and split controls

- The development loader and demo builder admit only pinned SHA-256 identities. A renamed copy of an admitted source is accepted under a non-reserved filename. An unrecognized file, copy, or symlink is rejected before its schema or labels are parsed. The verifier uses the same open file descriptor during checksum and parsing and checks for modification when finished. Adding a source requires reviewing its contents and committing a new identity. There is no runtime override. The KAN-36 three-way export is a separate research utility that reads test labels by design. Use neither that utility nor its exports for validation remediation.
- Sparkov accepts only the pinned official train CSV. ULB accepts its pinned single-file dataset. IEEE-CIS admits the pinned competition archive or an exact copy of its labelled training CSV for local academic use. Full-file byte hashing and ULB/IEEE clock or ID scans establish identity and boundaries. Held-out labels do not enter parsed development labels or scoring.
- ULB native development and KAN-36 shared export use the same 60/20/20 clock-group-start function. The second cut remains at 145,248 seconds, so no case reserved by v0.1 moves into development. The versioned three-way export now uses split version 3.
- ULB retains within-window repeats with unique row IDs. The primary validation excludes exact matches to training on V1–V28 and Amount. This is a conservative overlap rule because the source lacks an authoritative transaction key. The alternate full stream uses the same fitted candidate and same threshold. It retains the 561 matched records, all labelled legitimate. The paired evaluation reports their fixed-threshold workload alongside both rank budgets.

## KAN-33 label availability

The released sources lack confirmation timestamps for the included labels. The delivered estimates are retrospective. A short sensitivity analysis assumes 1 hour for ULB and 24 hours for Sparkov and IEEE-CIS. The train as-of time is the validation cut. The validation as-of time is the next reserved boundary for ULB and IEEE-CIS, and the last known development event for Sparkov. The test counts potentially immature train labels and applies a validation mask while holding model, scores and threshold fixed. The experimental gaps do not estimate actual confirmation delay or validate point-in-time availability of upstream features. Point-in-time retraining or evaluation requires reliable confirmation timestamps or an approved delay assumption.

## KAN-40 dashboard

The selected model displays cohort size and evaluation context, AP and ROC AUC, a 0.5%/1% budget table with K, Recall@K, Precision@K and Fraud Amount Recall@K, and fixed-threshold workload. The API exposes aggregate validation results from registry metadata. Offline ranking and threshold workload use separate displays. The graph exporter proposed in PR #14 is outside this delivery. Hosted CI and human acceptance are separate review steps.

## Reproduce

Run from the worktree root with the existing Python 3.11 environment. For a fresh setup, use the Python and dependencies in the historical handoff. Existing run directories and estimator versions are immutable. Pass distinct `--registry` and `--reports` roots for a parallel reproduction. The comparison command expects the run IDs shown here, including `v011-history` and `v011-cold`.

```sh
source .venv/bin/activate
DATA="$HOME/.cache/ai4life-core/raw"
IEEE="$HOME/Downloads/ieee-fraud-detection.zip"
REG=artifacts/core-v0.1.1/registry
REPORTS=experiments/core-v0.1.1
python -m scripts.train --dataset ulb --data "$DATA/ulb/creditcard.csv" --run-id v011
python -m scripts.train --dataset sparkov --data "$DATA/sparkov/fraudTrain.csv" --run-id v011-history
python -m scripts.train --dataset sparkov --data "$DATA/sparkov/fraudTrain.csv" --run-id v011-cold --cold
python -m scripts.train --dataset ieee-cis --data "$IEEE" --run-id v011 \
  --models dummy logistic catboost isolation_forest lightgbm
python -m scripts.check_remediation \
  --ulb "$DATA/ulb/creditcard.csv" --sparkov "$DATA/sparkov/fraudTrain.csv" --ieee "$IEEE" \
  --registry "$REG" --reports "$REPORTS" --output "$REPORTS/review-comparison.json"
python -m pytest -q
ruff check .
python -m pip check
```

To use the delivered registry and demo inputs:

```sh
python -m scripts.predict models
python -m scripts.predict single --dataset sparkov \
  --input artifacts/core-v0.1.1/demo/sparkov/single.json
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8011 --no-access-log
```

In a second terminal from the same worktree:

```sh
source .venv/bin/activate
AI4LIFE_API_PORT=8011 python -m streamlit run dashboard/app.py \
  --server.address 127.0.0.1 --server.port 8511 --server.headless true --browser.gatherUsageStats false
```

The browser UI is at [localhost:8511](http://127.0.0.1:8511). A single request with history accepts a `history` array alongside `transaction` at POST /predict. The CLI accepts `--history` with a JSON array file for its `single` command. For batch or replay use `scripts.predict batch` or `scripts.predict replay` with a native CSV and a new output filename.

## Before and after on validation

Sparkov CatBoost uses the same 224,989 rows and 1,249 fraud cases throughout. The previous cold and 1,000-row reset baselines were rerun from 87b903d. Top-K compares workloads at the same 1,124 alerts. The last three columns report each policy at its deployed validation threshold.

| Profile and mode | AP | Recall@K | Precision@K | TP | FP | Alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.1, continuous history | 0.972809 | 87.83% | 97.60% | 1,097 | 27 | 1,124 |
| v0.1, reset every 1,000 rows | 0.858188 | 75.74% | 84.16% | 1,063 | 519 | 1,582 |
| v0.1, reset every transaction | 0.757612 | 66.53% | 73.93% | 938 | 664 | 1,602 |
| v0.1.1, cold profile | 0.841489 | 73.18% | 81.32% | 912 | 208 | 1,120 |
| v0.1.1, continuous history | 0.972809 | 87.83% | 97.60% | 1,097 | 27 | 1,124 |

At equal K, the cold profile finds 914 frauds versus 831 for the old independent-request path. With a scalar threshold, ties leave the cold profile four slots below K and its more selective policy catches 26 fewer frauds than v0.1 cold at the original threshold while also producing 456 fewer false alerts. Their thresholds are 0.8993304886485858 and 0.8728941191321736 respectively. The older 1,000-row reset result used in-request history. A v0.1.1 cold batch deliberately scores independently and reproduces the single-request profile. Use replay when the batch represents an ordered history.

The Sparkov reference run checked 1,296,675 development rows, all 19 history-profile features, 60 chunks including 33 cut points inside timestamp groups, and future-append invariance. Maximum absolute rolling-amount difference from the integer-cents oracle fell from 2.64 × 10⁻¹¹ to 3.64 × 10⁻¹². The reproduced extreme-amount and equal-time-order failures passed the regression tests.

ULB CatBoost retained the same validation AP and threshold as v0.1 on the quarantine cohort. Restoring all 561 matched legitimate rows without refitting moved AP from 0.7899700224 to 0.7899657667. At the fixed threshold, 46 TP and 236 FP were unchanged. None of the 561 restored rows triggered a fixed-threshold alert across any of the four candidates. At 0.5%, K moved from 282 to 284 and CatBoost Recall@K stayed at 80.70%, with Precision@K moving from 16.31% to 16.20%. IEEE-CIS CatBoost AP and both budget results match v0.1 exactly. Of the 13 original candidate configurations, all ranking and workload metrics matched. The Sparkov history Logistic Regression threshold alone moved by approximately 4.4 × 10⁻¹⁶.

### Label-delay sensitivity

| Source | Assumption | Potentially immature train labels (fraud) | Excluded from full validation (fraud) | CatBoost AP after validation mask |
| --- | ---: | ---: | ---: | ---: |
| ULB | 1 hour | 6,342 (2) | 8,606 (12) | 0.758081 on primary quarantine |
| Sparkov | 24 hours | 1,817 (33) | 2,776 (23) | 0.972727 continuous, 0.841804 cold |
| IEEE-CIS | 24 hours | 3,774 (158) | 3,238 (116) | 0.578985 |

For ULB the primary quarantine cohort loses 8,511 rows, of which 12 are fraud, under this hypothetical label-delay mask. Sensitivity values use the unchanged models and thresholds. They describe different eligible populations.

## Evidence for independent review

- `experiments/core-v0.1.1/review-comparison.json` contains fresh-process re-evaluation of all 17 bundles, both ULB cohorts and the stated KAN-33 sensitivities. The re-evaluated primary metrics match the saved training outputs exactly.
- The run folders under `experiments/core-v0.1.1/` retain source fingerprints, cutoffs, configuration, candidate metrics and complete model comparisons. `verification/sparkov-oracle.json` and its local driver preserve the feature-level cross-check.
- `verification/v0.1-sparkov-reset-rerun.json` matches the prior audit baseline byte-for-byte. `verification/loopback-history.json` records actual HTTP and CLI parity for all three sources, scoring through all 17 bundles, the agreement between supplied-history single scoring and replay for a real Sparkov train example, and the two KAN-40 dashboard rows.
- `verification/pytest.txt` records 103 passing tests and two upstream FastAPI/Starlette deprecation warnings. Strict Ruff, dependency and whitespace checks pass. `verification/preservation.json` records verification of 88 unchanged v0.1 artifact and experiment files.
- The bundle registry and evidence paths are ignored by Git. Review locally or reproduce using the commands above. Repository publication, hosted CI and formal acceptance remain outside the local remediation.
