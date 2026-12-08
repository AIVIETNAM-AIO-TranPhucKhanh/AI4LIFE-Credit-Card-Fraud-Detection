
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
├── app.py                          # Streamlit entry point
├── dashboard/                      # Dashboard pages, transaction scoring and evaluation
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
├── requirements.txt                # Project Python dependencies
└── README.md                       # Project introduction (this file)
```

## Run the Streamlit dashboard

Use Python 3.11 or later and run these commands from the repository root.

```powershell
python -m pip install -r dashboard/requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. The root `requirements.txt` includes the dashboard dependencies and the project's research tools.

- **Dashboard** shows four KPIs, the risk score distribution or transaction activity over time, and detection outcomes for labeled rows. Select **View queue** to filter alerts by risk level, search by transaction ID, and open transaction details. **Export alerts** downloads all rows that match the filters. If no scores meet the threshold, the queue shows the highest score and offers a threshold that flags at least one row.
- **Single Transaction Check** scores a new transaction or a sample row whose features you can edit.
- **Batch Fraud Scan** scores an uploaded CSV or the active dataset and exports all rows with their scores, thresholds, and decisions.
- **Model & Threshold Lab** compares models on the same dataset and shows how precision, recall, and F1 vary with the decision threshold.

The lab and the sidebar share the threshold for development analysis. Demo models use the selected threshold for scoring. Registered models use their bundle threshold for **Single Transaction Check** and **Batch Fraud Scan**. Select **Menu** in the upper right to open the sidebar when it is collapsed. **Export report** downloads a JSON summary of the current result.

The workspace dataset selector offers **Synthetic demo** and the train and validation splits listed in current version 3 manifests under `data/processed/training`. The dashboard checks file checksums and chronological boundaries before scoring. Use `AI4LIFE_DATA_DIR` to point at a shared data directory. The final test split is reserved for offline evaluation. CardHistory-Fraud uses a preview of the first 50,000 rows of the selected development split.

Use **Batch Fraud Scan** to score UTF-8 CSV uploads. Provide one amount column named `Amount`, `amt`, `TransactionAmt`, or `amount` and any raw fields required by the selected model. The uploader excludes ground-truth columns named `Class`, `is_fraud`, `isFraud`, `label`, or `target` and keeps the threshold applied at submission for that scan. Labeled metrics and curves use train, validation, or synthetic data. Average precision (AP) and the curves require both classes. Amounts stay in source units. Transactions at or above the applied threshold enter the queue, and scores of 0.85 or higher have **Critical** priority.

The model selector always includes **Pattern baseline · demo** and **Amount baseline · demo**. These rules calculate uncalibrated risk scores from transaction features.

With the [Core Engine](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/15) in the checkout, the dashboard discovers registered bundles under `artifacts/core-v0.1.1/registry` or the path in `AI4LIFE_REGISTRY`. Select a manifest-backed development split for the model's dataset. The dashboard maps standard fields to the native input names and Core Engine checks bundle integrity before scoring. Sparkov history bundles use earlier rows within an ordered scan. Use a Sparkov cold-start bundle for single transactions.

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

## Validate experiment comparisons

Core Engine writes a `comparison.json` for one dataset, evaluation split, and feature profile. The report includes the data manifest checksum and a separate result for each model version on that cohort. The table uses AP, AP lift, and the two Core alert budgets. Each budget is rounded down to a count from 0.5% or 1% of the evaluation rows.

```text
python -m scripts.check_comparison_report --report tests/fixtures/core-comparison.json
```

Pass the path to a Core Engine report to check an actual experiment. A model entry can also include `precision_recall_curve` with paired `recall` and `precision` arrays when the evaluator provides curve points. CI validates the contract with synthetic results and runs the tests for any Core Engine or dashboard code present in the checkout.

## Export model comparison charts

With Matplotlib installed, provide the same Core report that the dashboard uses for its comparison table.

```text
python -m scripts.plot_metrics --report tests/fixtures/core-comparison.json --output-dir data/processed/comparison-plots
```

The exporter writes the model summary and one chart for each Top-K budget. It overlays the models' Precision–Recall curves when the report includes curve points. To plot AP across folds, pass at least two `--fold-report` arguments in chronological order. Each fold report uses the same dataset, split, feature profile, and model names.

---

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

After preparing the original files, run this from the repository root.

```powershell
python -m scripts.split_datasets all
```

Use a dataset argument from the download table for a single dataset. Use `--data-dir <path>` to select an existing data directory. Each run writes a version 3 manifest under `data/processed/training/<dataset>/v3-…` with the filenames, source checksums, currency, time origin, features and split rules. CardHistory-Fraud writes Parquet in batches. The other datasets write CSVs.

Use the same manifest for model development and the dashboard. [Transaction data contract](docs/Dataset-manifest.md)

```python
from pathlib import Path

from src.preprocessing.dataset_manifest import read_manifest
from src.preprocessing.training_data import load_prepared_split, write_training_splits

run = write_training_splits("ulb", Path("data"))
manifest = read_manifest(run / "manifest.json", dataset="ulb")
train = load_prepared_split("ulb", run, "train")
features = manifest["features"]
X_train = train[features["numeric"] + features["categorical"]]
y_train = train["is_fraud"]
```

Fit preprocessing on train and reuse the fitted pipeline for validation and offline test. For Sparkov and CardHistory-Fraud behavioral features, compute history only from transactions strictly earlier than the event being scored.

---

<div align="center">

### AI4LIFE

**Research Driven · Engineering Focused · Impact Oriented**

Building intelligent AI solutions for a safer financial ecosystem.

</div>
