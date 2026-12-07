# AI4LIFE Core Engine v0.1

This document records commit 87b903d. For current commands and validation evidence, see the [v0.1.1 handoff](Core-v0.1.1.md).

Run from the root of the implementation worktree. This local research MVP scores individual transactions and produces a decision to process normally or send for human review. Model and threshold selection used validation only. The [validation results](Core-validation.md) report workload and ranking on each source separately.

## Run the existing models

The delivery worktree contains a Python 3.11 environment, a private file registry under `artifacts/registry/`, and unlabelled example inputs from early training records in `artifacts/demo/`. The source-only Git checkpoint omits all three. On this machine:

```bash
cd "$HOME/Documents/ChatGPT/Project AIO - Fraud detection/AI4LIFE-Core-v0.1"
source .venv/bin/activate
python -m scripts.predict models
python -m scripts.predict single --dataset ulb --input artifacts/demo/ulb/single.json
mkdir -p outputs
python -m scripts.predict batch --dataset ieee-cis --input artifacts/demo/ieee-cis/batch.csv --output outputs/ieee-batch.csv
python -m scripts.predict replay --dataset sparkov --input artifacts/demo/sparkov/batch.csv --chunk-size 3 --output outputs/sparkov-replay.csv
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

In another terminal in this directory, run the following commands. Open [the dashboard](http://127.0.0.1:8501) or [the API schema](http://127.0.0.1:8000/openapi.json). Replay processes a chronological sequence. In the dashboard, advance the display one transaction at a time and download decisions. Choose a new filename for each CSV export.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/health
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

## Reproduce in a fresh worktree

The tested interpreter on this Mac is `~/miniforge3/envs/ai4life-infra/bin/python` (Python 3.11 with the native OpenMP library). From a fresh checkout of the local checkpoint:

```bash
"$HOME/miniforge3/envs/ai4life-infra/bin/python" -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt -r requirements-dashboard.txt
python -m pip check
python -m pytest -q
ruff check .
DATA="$HOME/.cache/ai4life-core"
ULB="$DATA/raw/ulb/creditcard.csv"
SPARKOV="$DATA/raw/sparkov/fraudTrain.csv"
IEEE="$HOME/Downloads/ieee-fraud-detection.zip"
python -m scripts.prepare_core_data --dataset ulb --data-dir "$DATA"
python -m scripts.prepare_core_data --dataset sparkov --data-dir "$DATA"
python -m scripts.train --dataset ulb --data "$ULB" --run-id full-v01
python -m scripts.train --dataset sparkov --data "$SPARKOV" --run-id full-v01
python -m scripts.train --dataset ieee-cis --data "$IEEE" --run-id full-v02-ieee --models dummy logistic catboost isolation_forest lightgbm
python -m scripts.evaluate --dataset ulb --data "$ULB"
python -m scripts.evaluate --dataset sparkov --data "$SPARKOV"
python -m scripts.evaluate --dataset ieee-cis --data "$IEEE"
python -m scripts.make_demo_inputs --dataset ulb --train-csv "$ULB" --output artifacts/demo/ulb
python -m scripts.make_demo_inputs --dataset sparkov --train-csv "$SPARKOV" --output artifacts/demo/sparkov
python -m scripts.make_demo_inputs --dataset ieee-cis --train-csv "$IEEE" --output artifacts/demo/ieee-cis
```

The private IEEE ZIP must already be available to an authorized participant. Use it for local noncommercial academic research. Keep inputs, artifacts and historical releases private. [IEEE-CIS competition rules, §B.7](https://www.kaggle.com/c/ieee-fraud-detection/rules)

Each new run reserves a new experiment ID. For a reproduction alongside delivered results, use `--registry artifacts/reproduction` and `--reports experiments/reproduction` on training and the same registry on evaluation. A failed partial fit leaves individually completed versions inspectable. Promotion only occurs after a complete comparison. Supply a new run ID for a retry. The original ULB and Sparkov runs predate the optional LightGBM configuration. Their four estimators use the same parameters as the delivered defaults.

## Contracts and scope

| Source | Profile and trained candidates | Input, history and validation |
|---|---|---|
| ULB–Worldline | ulb-native-v1 · dummy, logistic, CatBoost, Isolation Forest, two historical policies | Time + 28 ULB PCA inputs + nonnegative Amount. Time is metadata. Optional transaction_id disambiguates genuine repeated input rows. Chronological 60/20/20, with KAN-4 predictor overlap quarantine. |
| Sparkov | sparkov-native-v1 · dummy, logistic, CatBoost, Isolation Forest | Required trans_num, trans_date_trans_time, cc_num, merchant, category, amt. Use string IDs. Time-ordered history within stream. Last three calendar months of official training data for validation. |
| IEEE-CIS | ieee-cis-native-v1 · dummy, logistic, CatBoost, Isolation Forest, LightGBM | Transaction table only. IDs and relative time are metadata. Amount/log amount, product, card/address codes, email domains, C1–C14, selected D and M fields. Chronological 70/15/15. |
| S6E11 / CardHistory | KAN-36 acquisition code | No native scoring bundle. S6E11 train was absent locally and Kaggle required authentication. CardHistory requires a separate card-aware protocol. |
| Handbook / new bank feeds | No native scoring bundle | Require source contract, provenance and fitted model before registration. |

All three native profiles support single, batch and replay. GET /models lists ordered raw fields and available versions. POST /predict accepts dataset, optional version and transaction. POST /predict/batch accepts transactions. POST /predict/csv accepts a UTF-8 CSV body and the dataset query parameter. API limits are 1,000 transactions and 2 MiB per request. Label columns and unknown inputs fail validation. IEEE nullable measures use an explicit missing flag alongside a zero fill. Missing categories have a separate token. Training alone fits learned transforms. The complete native IEEE transaction schema can be provided, including documented unused columns. Identity tables are outside this profile.

Sparkov uses counts and spending over 1 hour, 24 hours and 7 days, historical mean, amount ratio, time since previous event, merchant familiarity and transaction/calendar fields. Equal-time events cannot see one another, including across chunk boundaries. Duplicate IDs and late events are rejected. Fresh sessions have zero counts and explicit cold-start sentinels. API requests are independent. Replay and CSV scoring carry history within one stream. Validation continues from training history, so the Sparkov validation figures describe a warm stream. Serving repeated independent single requests has a different history distribution. History and deduplication currently reside in memory and grow with replay length.

The registry publishes immutable versions with digests of metadata and joblib bytes. It checks model class order and fitted feature compatibility, and changes the dataset default atomically. Only trusted local operators can populate the directory. File hashes detect damage within that trust boundary. Responses include ID, dataset, feature profile, model name/version, review-priority score, threshold, review flag and decision.

## Research integrity and review

The ULB converter verifies pinned KAN-4 source and artifact bytes, preserves learned preprocessing and checks 128 original unlabelled training records for prediction parity. The historical logistic and CatBoost policies remain available by explicit version. To import into a new trusted registry:

```bash
python -m scripts.import_kan4 --source "$HOME/Projects/AI4LIFE-Credit-Card-Fraud-Detection"
```

ULB retained all 170,882 training rows. Removing 561 historical predictor overlaps from 56,963 validation-stream records left 56,402. The reserved suffix contains 56,962 rows. Sparkov used only the official training file. IEEE used the transaction table's full clock and ID columns to determine boundaries and read development labels only. Previous ULB and IEEE studies examined historical holdouts. This implementation supplies development evidence. Label availability times are unavailable, so delayed confirmation and online feedback remain untested.

Review the cohort cutoffs and repeat policy, the equal-time history test across chunks, the warm-to-cold performance gap, class weighting and fixed-budget behavior under drift. KAN-4 contains historical full-data EDA. A future final assessment needs a locked protocol and a genuinely independent cohort where available. Geography, identity joins, calibration, cross-source transfer, MLP and autoencoder comparisons are follow-up experiments. Public deployment, durable account history and bank integration require additional work.

## Repository and ticket audit on 5 December 2026

Base main `00b72028fee62ddccfea0c5903d499723c9f7006`. The local integration commit `38acc7dedc9cfef051c8cb9dd7ec950547379f86` includes PR #12 head `e911c2de19b7cb989680e9b1ead81abb1eefba48` unchanged in Git ancestry. The native development loader adapts its split policy to avoid reading held-out labels. KAN-30 supplies the existing source preparation utilities. KAN-33 and KAN-34 informed leakage and metric checks. Existing KAN-4 source, reports and frozen bundle files were read from their original checkout.

| Jira work | Status observed | Assignee and due date | GitHub or requirement |
|---|---|---|---|
| KAN-4, 10, 29, 30, 33 | Done | Huy (4, 33), Phúc Khánh (10), Đức Anh (29, 30). Nov 28 except KAN-4 with no due date | KAN-4 historical local experiments. PRs #5, #6, #11, #7 merged. |
| KAN-27, 32, 34 | In Review | Phúc Khánh (27, 34), Huy (32), Nov 28 | PRs #9, #8, #10 merged. |
| KAN-6 | Idea | Huy, Dec 3 | Phase 2 epic explicitly asks for reproducible logistic and boosting, a model bundle, real API and a dashboard calling it. |
| KAN-36 | To Do | Đức Anh, Dec 2 | PR #12 open with successful CI. Full native sources and temporal splits. |
| KAN-37, 38, 39 | To Do | Đức Anh (37), Huy (38, 39), Dec 4 | Browser UI, supervised pipeline, unsupervised baseline. No numeric performance floor supplied by these tickets. |
| KAN-40, 41 | In Progress | Phúc Khánh, Dec 4 | PRs #14 and #13 open. Ordinary CI succeeded on both heads; model-delivery workflows reported failure. Metrics presentation and leakage/quality checks. |

Phase 2 work was visible under epic KAN-6 and GD2 labels. A separately dated sprint was not verified. The KAN-40/41 branches contain their own shared-feature, two-stage release pipeline. The proposed PR scope is native model training, registry, evaluation and serving, after reconciling the final KAN-36 merge strategy. Compare the implementation commit against its local integration parent to isolate the new work. Do not replay KAN-36 commits if the team squash-merges #12. No remote publication, Jira transitions, or independent approval occurred in this delivery. [Jira epic](https://ai4life-team.atlassian.net/browse/KAN-6) · [KAN-36 PR](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/12)
