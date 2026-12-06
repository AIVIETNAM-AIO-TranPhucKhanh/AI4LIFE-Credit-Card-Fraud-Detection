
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
├── dashboard/                      # Monitoring UI built with Gradio; calls the pipeline / API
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

## Prepare transaction datasets

Run these commands from the repository root. Each command downloads or reuses the original files and creates a random CSV sample.

For downloads, install the CLI with `python -m pip install kaggle` and sign in with `kaggle auth login`. If you use Kaggle's Legacy API Credentials, save `kaggle.json` at `~/.kaggle/kaggle.json` (`%USERPROFILE%\.kaggle\kaggle.json` on Windows). The CLI and authentication are only needed for downloads. [Kaggle authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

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

For IEEE-CIS downloads, each member must accept the competition rules using their authenticated Kaggle account. Kaggle grants access per account, separately from access to the private Git repository. The IEEE-CIS sample left-joins the labeled transactions with identity data by `TransactionID`. Keep the archive, extracted files, and samples local in the ignored paths above. [IEEE-CIS competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)

If you already downloaded the archive, place it at `data/ieee-fraud-detection.zip`. The command reuses it without Kaggle authentication.

---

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

<div align="center">

### AI4LIFE

**Research Driven · Engineering Focused · Impact Oriented**

Building intelligent AI solutions for a safer financial ecosystem.

</div>
