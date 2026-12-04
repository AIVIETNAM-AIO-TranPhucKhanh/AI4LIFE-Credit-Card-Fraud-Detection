# Validation on native transaction streams

Each row represents one fitted candidate evaluated on the complete declared validation cohort. Top-K uses floor of the stated fraction of rows, descending score and ascending lexical transaction ID for ties. Fraud amount recall measures the share of absolute labelled fraud value in the selected transactions. The online policy uses score ≥ threshold, selected on validation to admit the largest attainable count within a 0.5% budget. Ties can reduce this count to zero. Undefined ratios are shown as —.

## ulb · ulb-native-v1

Train 170,882 rows (360 fraud). Validation 56,402 rows (57 fraud). Run `full-v01`. Selected **catboost** by validation AP, followed by recall at 0.5% and fixed candidate order. Holdout excluded.

| Candidate | AP | ROC AUC | K at 0.5% | Recall@K | Precision@K | Fraud amount recall@K | K at 1% | Recall@K | Precision@K | Fraud amount recall@K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.0010 | 0.5000 | 282 | 0.0000 | 0.0000 | 0.0000 | 564 | 0.0000 | 0.0000 | 0.0000 |
| logistic | 0.7723 | 0.9708 | 282 | 0.8421 | 0.1702 | 0.6757 | 564 | 0.8596 | 0.0869 | 0.7348 |
| catboost | 0.7900 | 0.9757 | 282 | 0.8070 | 0.1631 | 0.6345 | 564 | 0.8421 | 0.0851 | 0.6955 |
| isolation_forest | 0.0225 | 0.9399 | 282 | 0.0877 | 0.0177 | 0.0801 | 564 | 0.2456 | 0.0248 | 0.3375 |

| Candidate | Threshold | Alerts | Precision | Recall | FPR | Alert rate | Fit seconds | Single-estimator P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.00210671692 | 0 | — | 0.0000 | 0.0000 | 0.0000 | 0.0107 | 0.0654 |
| logistic | 0.90704492 | 282 | 0.1702 | 0.8421 | 0.0042 | 0.0050 | 0.1340 | 0.6376 |
| catboost | 0.0180902957 | 282 | 0.1631 | 0.8070 | 0.0042 | 0.0050 | 1.8335 | 0.4146 |
| isolation_forest | 0.635855348 | 282 | 0.0177 | 0.0877 | 0.0049 | 0.0050 | 0.1185 | 2.9814 |

Source SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. Machine-readable full precision, confusion counts, recall at fixed FPR, AP lift, 256-row latency and split metadata are in `experiments/ulb/full-v01/`.

## sparkov · sparkov-native-v1

Train 1,071,686 rows (6,257 fraud). Validation 224,989 rows (1,249 fraud). Run `full-v01`. Selected **catboost** by validation AP, followed by recall at 0.5% and fixed candidate order. Holdout excluded.

| Candidate | AP | ROC AUC | K at 0.5% | Recall@K | Precision@K | Fraud amount recall@K | K at 1% | Recall@K | Precision@K | Fraud amount recall@K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.0056 | 0.5000 | 1124 | 0.0024 | 0.0027 | 0.0026 | 2249 | 0.0064 | 0.0036 | 0.0059 |
| logistic | 0.4000 | 0.9884 | 1124 | 0.4500 | 0.5000 | 0.6008 | 2249 | 0.7654 | 0.4251 | 0.8982 |
| catboost | 0.9728 | 0.9993 | 1124 | 0.8783 | 0.9760 | 0.9127 | 2249 | 0.9808 | 0.5447 | 0.9966 |
| isolation_forest | 0.4647 | 0.9325 | 1124 | 0.4444 | 0.4938 | 0.6443 | 2249 | 0.5460 | 0.3032 | 0.7720 |

| Candidate | Threshold | Alerts | Precision | Recall | FPR | Alert rate | Fit seconds | Single-estimator P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.00583846388 | 0 | — | 0.0000 | 0.0000 | 0.0000 | 0.0182 | 0.0839 |
| logistic | 0.999548247 | 1124 | 0.5000 | 0.4500 | 0.0025 | 0.0050 | 1.1696 | 1.1969 |
| catboost | 0.872894119 | 1124 | 0.9760 | 0.8783 | 0.0001 | 0.0050 | 28.9922 | 0.2411 |
| isolation_forest | 0.549867866 | 1124 | 0.4938 | 0.4444 | 0.0025 | 0.0050 | 0.6904 | 2.2330 |

Source SHA-256 `fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d`. Machine-readable full precision, confusion counts, recall at fixed FPR, AP lift, 256-row latency and split metadata are in `experiments/sparkov/full-v01/`.

## ieee-cis · ieee-cis-native-v1

Train 413,378 rows (14,538 fraud). Validation 88,581 rows (3,042 fraud). Run `full-v02-ieee`. Selected **catboost** by validation AP, followed by recall at 0.5% and fixed candidate order. Holdout excluded.

| Candidate | AP | ROC AUC | K at 0.5% | Recall@K | Precision@K | Fraud amount recall@K | K at 1% | Recall@K | Precision@K | Fraud amount recall@K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.0343 | 0.5000 | 442 | 0.0046 | 0.0317 | 0.0121 | 885 | 0.0112 | 0.0384 | 0.0284 |
| logistic | 0.3230 | 0.8471 | 442 | 0.1059 | 0.7285 | 0.0603 | 885 | 0.1650 | 0.5672 | 0.1269 |
| catboost | 0.5821 | 0.9326 | 442 | 0.1354 | 0.9321 | 0.1191 | 885 | 0.2587 | 0.8893 | 0.2003 |
| isolation_forest | 0.0712 | 0.6394 | 442 | 0.0217 | 0.1493 | 0.0154 | 885 | 0.0470 | 0.1616 | 0.0269 |
| lightgbm | 0.5271 | 0.9103 | 442 | 0.1262 | 0.8688 | 0.0606 | 885 | 0.2479 | 0.8520 | 0.1606 |

| Candidate | Threshold | Alerts | Precision | Recall | FPR | Alert rate | Fit seconds | Single-estimator P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.0351687801 | 0 | — | 0.0000 | 0.0000 | 0.0000 | 0.0100 | 0.0630 |
| logistic | 0.970238351 | 442 | 0.7285 | 0.1059 | 0.0014 | 0.0050 | 17.8651 | 9.2118 |
| catboost | 0.985832243 | 442 | 0.9321 | 0.1354 | 0.0004 | 0.0050 | 75.4664 | 0.4546 |
| isolation_forest | 0.369317765 | 442 | 0.1493 | 0.0217 | 0.0044 | 0.0050 | 1.1120 | 10.1579 |
| lightgbm | 0.975776325 | 442 | 0.8688 | 0.1262 | 0.0007 | 0.0050 | 3.4392 | 5.5902 |

Source SHA-256 `4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829`. Machine-readable full precision, confusion counts, recall at fixed FPR, AP lift, 256-row latency and split metadata are in `experiments/ieee-cis/full-v02-ieee/`.

## Verification

The isolated Python environment passed 93 tests. Strict Ruff, pip dependency checks and Git whitespace checks passed. Pytest emitted 10 upstream deprecation warnings (eight Pandas warnings in KAN-36, one FastAPI OpenTelemetry import and one Starlette test-client warning). The fresh-install check exposed an incompatible telemetry call on HTTP requests. Disabling unused local API telemetry resolved it. See experiments/verification/pytest-final.log and loopback-final.json in the delivery worktree.

All 19 registry versions returned scores through real loopback HTTP. For all three sources the default model agreed across CLI single, HTTP single, JSON batch, CSV batch and chronological replay on 12 early training records per source. The Streamlit service returned healthy, scored a ULB transaction through the API, advanced a Sparkov CSV replay and exposed the export action. Each selected model reproduced all of its stored validation metrics when loaded into a new Python process. Wall-clock fit times and latency depend on hardware and system load.

Validation selection and thresholding use the same window and can yield optimistic figures. The first four-model IEEE experiment remains separately preserved as full-v01-ieee. The second retained the same features and settings and added LightGBM. Counts of registered versions include both IEEE runs and the two historical ULB policies. Neither historical policies nor the earlier IEEE comparison enter the rows above.
