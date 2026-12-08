
<div align="center">

# AI4LIFE
### Credit Card Fraud Detection & Early Warning System

**Leveraging Machine Learning to Detect Financial Fraud, Assess Transaction Risk, and Enable Early Intervention.**

![Status](https://img.shields.io/badge/Status-In%20Development-blue?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-F97316?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-FinTech-059669?style=flat-square)
![Release](https://img.shields.io/badge/MVP-Planned-purple?style=flat-square)

[Overview](#overview) ·
[Research](#research-focus) ·
[Architecture](#system-architecture) ·
[Evaluation](#evaluation-framework) ·
[Roadmap](#development-roadmap) ·
[Team](#team)

</div>

---

## Overview

Financial fraud remains a critical challenge for banks, financial institutions, payment platforms, and their customers.

Despite advances in cybersecurity and financial technology, fraudulent transactions continue to evolve, exposing limitations in conventional rule-based fraud detection systems.

**AI4LIFE** is a research-oriented AI engineering project focused on developing an intelligent fraud detection and early warning system capable of identifying suspicious credit card transactions, assessing transaction-level risk, and supporting timely decision-making.

The project bridges Machine Learning research and practical financial risk management, with an emphasis on detection effectiveness, reliability, and real-world applicability.

### Mission

> Make financial transactions safer through intelligent, reliable, and practical AI solutions.

### Vision

Develop a scalable fraud risk assessment framework that could serve as a foundation for future integration into banking, FinTech, and digital payment ecosystems.

## Team

| Member | Role | Area of Responsibility |
|---|---|---|
| Trịnh Gia Huy | AI Engineer — Model | Model research, training, evaluation and optimization |
| Nguyễn Đức Thông | AI Engineer — Data | Data analysis, preprocessing and feature engineering |
| Phạm Đức Anh | AI Engineer — Pipeline | ML pipeline, inference services and API integration |
| Trần Phúc Khánh | Tech Leader | System architecture, technical direction and integration |
| Hồ Nguyễn Thuỳ Dung | QA / Reviewer | Testing, code review and experimental validation |

---

---

## Repository Structure

The repository follows a modular AI engineering architecture.

```text
AI4LIFE-Credit-Card-Fraud-Detection/
│
├── config/                         # Experiment and system configurations (model params, thresholds, paths)
│
├── data/                           # Datasets
│   ├── raw/                        # Original downloaded data, never modified
│   └── processed/                  # Cleaned / split data produced by src/preprocessing
│
├── src/                            # Core, reusable code — imported by scripts, dashboard and tests
│   ├── preprocessing/              # Data validation, cleaning, chronological train/val/test split
│   ├── features/                   # Behavioral features from past transactions only (velocity, amount vs. card average, time of day)
│   ├── models/                     # Model definitions (Logistic Regression, boosting, ...)
│   ├── training/                   # Training routines: data + config -> fitted model
│   ├── evaluation/                 # Metrics (AP, Recall@K, FPR), threshold selection, error analysis
│   └── pipeline/                   # End-to-end flow: raw transaction -> fraud risk score
│
├── app.py                          # Streamlit workspace for development and alert review
├── dashboard/                      # Workspace modules and the Core Engine HTTP client
├── scripts/                        # Runnable entry points (download data, train, evaluate); thin wrappers over src/
├── tests/                          # Pytest unit and integration tests for src/; run by CI on every PR
│
├── docs/                           # Research and technical documentation
│   ├── Project-overview.md         # Problem statement, research questions, objectives
│   ├── Model-ideas.md              # Proposed system architecture and modelling strategy
│   └── Evaluation-framework.md     # Metrics and evaluation protocol
│
├── .github/
│   ├── workflows/ci.yml            # CI: lint (ruff) + pytest on every pull request and push to main
│   ├── ISSUE_TEMPLATE/             # Bug report form (bug.yml); blank issues disabled (config.yml)
│   ├── pull_request_template.md    # Default pull request description (summary, Jira key, reviewer)
│   └── CODEOWNERS                  # Required approvers for main: Trần Phúc Khánh or Trịnh Gia Huy
│
├── .gitignore                      # Excludes local datasets and .env
├── requirements.txt                # Python dependencies (installed by CI and for local setup)
└── README.md                       # Project introduction (this file)
```

## Run the Streamlit dashboard

Use Python 3.11 or later and run these commands from the repository root.

```powershell
python -m pip install -r dashboard/requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. The root `requirements.txt` includes the dashboard dependencies and the project's research tools.

- **Dashboard** opens by default with model comparison. Choose a dataset, evaluation set, and feature profile, then select one or more registered model versions. Validation is the default. Rank the models by AP, AP lift, Recall@K, Precision@K, or Fraud Amount Recall@K. The 0.5% and 1% review budgets show the exact number of transactions in the top K. Expand **Fixed-threshold alerts** to see the registered threshold and alert count for each version.
- **Fraud Overview** shows four KPIs, the risk score distribution or transaction activity over time, and detection outcomes for labeled rows. Select **View queue** to filter alerts by risk level, search by transaction ID, and open transaction details. **Export alerts** downloads all rows that match the filters. If no scores meet the threshold, the queue shows the highest score and offers a threshold that flags at least one row.
- **Single Transaction Check** scores a new transaction or a sample row whose features you can edit.
- **Batch Fraud Scan** scores an uploaded CSV or the active dataset and exports all rows with their scores, thresholds, and decisions.
- **Model & Threshold Lab** compares models on the same dataset and shows how precision, recall, and F1 vary with the decision threshold.

The lab and the sidebar share the threshold for development analysis. Demo models use the selected threshold for scoring. Registered models use their bundle threshold for **Single Transaction Check** and **Batch Fraud Scan**. Select **Menu** in the upper right to open the sidebar when it is collapsed. **Export report** downloads a JSON summary of the current result.

The workspace dataset selector offers **Synthetic demo** and the train and validation splits listed in `AI4LIFE_DEVELOPMENT_CATALOGS`. Set this variable to a JSON array with `manifest`, `dataset`, `sha256`, and `protocol` for each approved source. Obtain the manifest SHA-256 from the Data Owner through an independent channel. For native Core inputs use `custodian-pinned-development-csv-v1`. For standardized inputs use the corresponding [KAN-36 v3 protocol ID](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/blob/b1adf709a2e41f9f159df84119becca51d64a917/docs/TEAM_DEVELOPMENT_PROTOCOL.md). The workspace validates checksums and split boundaries before showing labeled metrics. The final test split is reserved for offline holdout evaluation.

Use **Batch Fraud Scan** to score UTF-8 CSV uploads. Provide one amount column named `Amount`, `amt`, `TransactionAmt`, or `amount` and any raw fields required by the selected model. The uploader excludes ground-truth columns named `Class`, `is_fraud`, `isFraud`, `label`, or `target` and keeps the threshold applied at submission for that scan. Labeled metrics and curves use train, validation, or synthetic data. Average precision (AP) and the curves require both classes. Amounts stay in source units. Transactions at or above the applied threshold enter the queue, and scores of 0.85 or higher have **Critical** priority.

The scoring pages include **Pattern baseline · demo** and **Amount baseline · demo**. These rules calculate uncalibrated risk scores from transaction features.

The workspace uses the [Core Engine](docs/Core-v0.1.1.md) to discover registered bundles under `artifacts/core-v0.1.1/registry` or the path in `AI4LIFE_REGISTRY`. Install `requirements-core.txt` for the registered model dependencies. Select an approved native partition that matches the model's dataset. Core Engine validates bundle integrity, transforms native inputs and scores each request. Sparkov history bundles use earlier rows within an ordered scan. Use a Sparkov cold-start bundle for single transactions.

Use `app.py` for the development workspace. The API demo in `dashboard/app.py` runs alongside the Core Engine HTTP server described in the [serving guide](docs/Core-v0.1.1.md).

### Populate the dashboard comparison

Run a Core experiment with an approved native catalog. Set `$catalog` to the local ULB manifest path and `$catalogSha` to its independently provided SHA-256. This example registers a model, exports its training and validation metrics, and then writes a fresh validation report with a precision–recall curve.

```powershell
python -m pip install -r requirements-core.txt
python -m scripts.train --dataset ulb --catalog $catalog --catalog-sha256 $catalogSha --run-id ulb-comparison --model logistic --report-training
python -m scripts.evaluate --dataset ulb --catalog $catalog --catalog-sha256 $catalogSha --version ulb-comparison-logistic --dashboard-reports experiments/dashboard-reports
$env:AI4LIFE_REPORTS = "$PWD/experiments/dashboard-reports"
python -m streamlit run app.py
```

The page reads `comparison.json` and its `data-manifest.json` from `experiments/core-v0.1.1/<dataset>/<run-id>/`, or from the root configured by `AI4LIFE_REPORTS`. A version appears when the report matches the registered bundle and its development scope. Bundles trained with a catalog also verify its pin on re-evaluation. Use the training report root to view the in-sample report from `--report-training`, which uses the threshold set on validation.

New Core runs include Precision–Recall points. Existing reports can still populate the ranking. Chronological fold results are optional. To include them, an experiment report can provide a top-level `folds` array in chronological order. Each entry has a `fold` label, the parent `evaluation_split`, the SHA-256 of its evaluation transaction IDs in `cohort_sha256`, and a `models` object keyed by Core candidate name. Each model row includes `model_version` and the metrics returned by Core `evaluate`. The chart aligns versions using the fold cohort identifiers. The default Core training command exports a single chronological validation evaluation.

## Prepare transaction datasets

Run these commands from the repository root. To download the five project datasets into `data/raw/`, use:

```powershell
python -m scripts.prepare_datasets all
```

Use a dataset name in place of `all` to download one source. Add `--download-only` for Sparkov, ULB, or IEEE-CIS to skip sampling. Pass `--data-dir <path>` to use a different data directory. Complete local downloads are reused. In `all` mode, the script reports failed sources, continues with the other datasets, and exits with status 1 if any download fails.

| Dataset argument | Source | Download directory |
| --- | --- | --- |
| `sparkov` | Kaggle dataset | `data/raw/sparkov/` |
| `ulb` | Kaggle dataset | `data/raw/ulb/` |
| `ieee-cis` | Kaggle competition | `data/raw/ieee-cis/` |
| `s6e11` | Kaggle competition | `data/raw/s6e11/` |
| `cardhistory-fraud` | Hugging Face | `data/raw/cardhistory-fraud/` |

For Kaggle, install the CLI with `python -m pip install kaggle` and sign in with `kaggle auth login`. If you use Kaggle's Legacy API Credentials, save `kaggle.json` at `~/.kaggle/kaggle.json` (`%USERPROFILE%\.kaggle\kaggle.json` on Windows). Accept each competition's rules with your own account before downloading IEEE-CIS or S6E11. Keep competition files in the ignored local directories. [Kaggle authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication) · [IEEE-CIS rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) · [S6E11 rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules)

If you already have `data/ieee-fraud-detection.zip`, the download command reuses it and fills in any missing competition CSVs. For CardHistory-Fraud, install `huggingface_hub` with pip. The downloader preserves the 13 transaction shards, episode and reissue tables, and attribution files at the pinned dataset revision. [CardHistory-Fraud files](https://huggingface.co/datasets/toloka/CardHistory-Fraud#files)

### Create small CSV samples

The following commands download or reuse the source files and create a random CSV sample.

```powershell
python -m scripts.prepare_datasets ulb --seed 42
python -m scripts.prepare_datasets sparkov --seed 42
python -m scripts.prepare_datasets sparkov --cards 20 --seed 42
python -m scripts.prepare_datasets ieee-cis --seed 42
```

The default is 25,000 rows per sample and 10,000 rows for Sparkov test. In row mode, set `--rows` to change the sample size and `--test-rows` to change the Sparkov test size. For Sparkov card mode, set `--cards` to the number of cards to sample. Omit `--seed` to draw a new sample. The script prints each output path and its fraud count.

| Dataset | Original files | CSV samples |
| --- | --- | --- |
| ULB–Worldline | `data/raw/ulb/creditcard.csv` | `data/processed/ulb_small/rows-25000_seed-42/creditcard.csv` |
| Sparkov | `data/raw/sparkov/` | Row sample at `data/processed/sparkov_small/train-25000_test-10000_seed-42_pandas/`<br>Card sample at `data/processed/sparkov_small/cards-20_seed-42/` |
| IEEE-CIS | `data/ieee-fraud-detection.zip`<br>`data/raw/ieee-cis/` | `data/processed/ieee_cis_small/rows-25000_seed-42/train.csv` |

Row samples are for pipeline smoke tests. Sparkov card mode selects card IDs from the original train split and keeps all transactions for those IDs in each original split. Use this mode to test behavioral features, computing history from transactions strictly earlier than the transaction being scored. Run full experiments with the original files.

The IEEE-CIS sample left-joins the labeled transactions with identity data by `TransactionID`.

## Dataset Credits

This project uses the following public datasets. All rights belong to their respective authors; please follow each license when using the data.

| Dataset | Authors / Provider | Source | License |
|---|---|---|---|
| Credit Card Transactions Fraud Detection (Sparkov) | Kartik Shenoy; generated with the Sparkov Data Generation tool by Brandon Harris | [Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) · [Sparkov Data Generation](https://github.com/namebrandon/Sparkov_Data_Generation) | CC0: Public Domain |
| IEEE-CIS Fraud Detection | Vesta Corporation and IEEE Computational Intelligence Society (2019) | [Kaggle competition](https://www.kaggle.com/competitions/ieee-fraud-detection) | Kaggle competition rules: non-commercial use only, no redistribution |
| Credit Card Fraud Detection (ULB) | Machine Learning Group, Université Libre de Bruxelles, and Worldline | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Open Database License (ODbL) 1.0 |
| Predicting Credit Card Fraud (Playground Series S6E11) | Kaggle (2026) | [Kaggle competition](https://www.kaggle.com/competitions/playground-series-s6e11) | CC BY 4.0 |
| CardHistory-Fraud | Igor Tica and Oleg Zubkov, Toloka AI BV (2026); built on IBM's TabFormer data | [Hugging Face](https://huggingface.co/datasets/toloka/CardHistory-Fraud) · [GitHub](https://github.com/Toloka/CardHistory-Fraud) · [IBM TabFormer](https://github.com/IBM/TabFormer) | Apache License 2.0 (TabFormer: Apache License 2.0) |

**Citations**

- **ULB:** Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI), 2015.
- **CardHistory-Fraud:**

  ```bibtex
  @misc{cardhistoryfraud2026,
    title  = {CardHistory-Fraud: card fraud that hides in the history},
    author = {Tica, Igor and Zubkov, Oleg},
    year   = {2026},
    note   = {Toloka},
    url    = {https://huggingface.co/datasets/toloka/CardHistory-Fraud}
  }
  ```

- **IBM TabFormer** (base data of CardHistory-Fraud): Inkit Padhi et al. *Tabular Transformers for Modeling Multivariate Time Series.* ICASSP 2021 (arXiv:2011.01843); Erik Altman. *Synthesizing Credit Card Transactions.* arXiv:1910.03033, 2019.
- CardHistory-Fraud also uses city coordinates from [GeoNames](https://www.geonames.org) (CC BY 4.0); see the dataset's `NOTICE` file.

---

## Split full datasets for training

Use this splitter for the historical Core v2 protocol. For the Dashboard workspace, request approved KAN-36 v3 or native development projections as described above. Run the historical splitter from the repository root after preparing its source files.

```powershell
python -m scripts.split_datasets all
```

Pass `sparkov`, `ulb`, or `ieee-cis` to process one dataset. Pass `--data-dir <path>` to point at an existing `data` directory. The script prints the output directory under `data/processed/training/<dataset>/v2-…` and saves `train.csv`, `val.csv`, `test.csv`, and `manifest.json` there. The manifest records raw file metadata, time origin, cutoffs, row counts, and fraud counts and rates. The script reuses a complete run for the same split version and source file sizes and modification times.

| Dataset | Chronological split |
| --- | --- |
| Sparkov | Use the last three calendar months of `fraudTrain.csv` as validation and keep `fraudTest.csv` as test. |
| ULB | Split `creditcard.csv` approximately 60/20/20 into train/val/test. |
| IEEE-CIS | Split labeled `train_transaction.csv` approximately 70/15/15 into train/val/test. The Kaggle competition test data has no public labels. [Competition data](https://www.kaggle.com/c/ieee-fraud-detection/data?select=train_transaction.csv) |

Each dataset has its own time axis. Rows with the same timestamp stay together, so realized ratios can vary slightly. The splitter checks transaction IDs for Sparkov and IEEE-CIS. ULB has no transaction ID and retains its published rows, including duplicates with the same timestamp. These retrospective splits use the supplied labels. See the [KAN-33 leakage checklist](docs/Temporal-split-checklist.md) and [KAN-27 dataset analysis](docs/data-analysis.md#đặc-trưng-đề-xuất-cho-từng-dataset).

| Shared column | Sparkov | ULB | IEEE-CIS | Role |
| --- | --- | --- | --- | --- |
| `time_seconds` | `trans_date_trans_time` | `Time` | `TransactionDT` | Split key and elapsed seconds from the first transaction in each dataset |
| `amount` | `amt` | `Amount` | `TransactionAmt` | The shared model input, in each source's original units |
| `is_fraud` | `is_fraud` | `Class` | `isFraud` | Binary target, with `1` for fraud |

The shared CSVs support an amount-only comparison baseline. Use `SHARED_FEATURES` to select its inputs. ULB native and shared use the same chronological boundaries. Shared exports retain all validation rows. Core Engine ULB uses predictor-overlap quarantine for its primary validation and reports the full validation stream separately. The files retain the original amount units, and the time axes have separate origins. The `V*` columns in ULB and IEEE-CIS represent different features.

Full loaders preserve the source columns. Call one loader with `Path("data")` to work with that dataset's native features.

| Dataset | Full reader |
| --- | --- |
| Sparkov | `src.preprocessing.sparkov.load_sparkov` returns the original train and test frames with card IDs as text. |
| ULB | `src.preprocessing.ulb.load_ulb` returns every transaction and the original PCA columns. |
| IEEE-CIS | `src.preprocessing.ieee_cis.load_ieee_cis` returns every labeled transaction and left-joins available identity data. |

```python
from pathlib import Path

from src.preprocessing.training_data import LABEL_COLUMN, SHARED_FEATURES, load_training_splits

splits = load_training_splits("ulb", Path("data"))
X_train = splits["train"][list(SHARED_FEATURES)]
y_train = splits["train"][LABEL_COLUMN]
```

Pass `schema="native"` to `load_training_splits` to get all source columns and the original label name in each split, plus `time_seconds`. Select the input columns for each experiment explicitly. For Sparkov behavioral features, carry earlier transactions across split boundaries and compute history strictly before the transaction being scored. Fit any preprocessing on train and reuse it for validation and test.

---

<div align="center">

### AI4LIFE

**Research Driven · Engineering Focused · Impact Oriented**

Building intelligent AI solutions for a safer financial ecosystem.

</div>

## Core Engine v0.1.1

Start with the [v0.1.1 remediation handoff](docs/Core-v0.1.1.md) for validated Sparkov history modes, source admission, thresholds and reproducibility.

## Historical Core Engine v0.1

For local model bundles, native transaction scoring, the HTTP API and the Streamlit dashboard, start with the [implementation and review handoff](docs/MVP-implementation-handoff.md). The handoff includes the full-source preparation and validation commands.
