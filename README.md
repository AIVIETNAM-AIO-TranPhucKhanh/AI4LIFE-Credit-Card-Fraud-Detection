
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
├── app.py                          # Khởi chạy dashboard Streamlit
├── dashboard/                      # Giao diện, chấm điểm và đánh giá giao dịch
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

## Chạy dashboard Streamlit

Từ thư mục gốc của repo, dùng Python 3.11 trở lên và chạy các lệnh sau trong môi trường Python của bạn.

```powershell
python -m pip install -r dashboard/requirements.txt
streamlit run app.py
```

Mở địa chỉ Local URL mà Streamlit in ra, mặc định là `http://localhost:8501`. File `requirements.txt` ở thư mục gốc cũng bao gồm các thư viện dashboard cùng các thư viện nghiên cứu của dự án.

- **Dashboard** hiển thị bốn KPI, phân phối điểm hoặc lượng giao dịch theo thời gian, cùng kết quả phát hiện trên các hàng có nhãn. Chọn **View queue** để đến danh sách cảnh báo. Bạn có thể lọc theo mức rủi ro, tìm theo ID và chọn một hàng để mở chi tiết tại chỗ. **Export alerts** tải CSV của toàn bộ kết quả khớp bộ lọc. Nếu ngưỡng hiện tại chưa tạo cảnh báo nào, giao diện hiển thị điểm cao nhất và cho phép áp dụng một ngưỡng có kết quả.
- **Single Transaction Check** cho phép nhập một giao dịch mới hoặc sửa đặc trưng của một hàng mẫu trước khi chấm. **Batch Fraud Scan** nhận CSV riêng hoặc dùng dataset đang mở và xuất toàn bộ giao dịch kèm điểm, ngưỡng và quyết định.
- **Model & Threshold Lab** so sánh các model trên cùng dữ liệu và cho thấy precision, recall, F1 thay đổi theo ngưỡng. Bạn có thể chỉnh ngưỡng ngay trong Lab hoặc trong sidebar. Cả hai điều khiển đồng bộ và áp dụng cho cả bốn trang. Khi sidebar thu gọn, chọn **Menu** ở góc trên bên phải để mở. **Export report** lưu bản tóm tắt JSON của kết quả đang xem.

Dashboard đọc các mẫu ULB, Sparkov, IEEE-CIS và các tập train/val/test có manifest trong `data/processed/training`. Bạn cũng có thể đặt mẫu CSV hoặc Parquet vào `data/samples/`. Nguồn **Synthetic demo** luôn có sẵn.

CSV tải lên dùng UTF-8, cần một cột số tiền trong `Amount`, `amt`, `TransactionAmt`, `amount`. Nhãn `Class`, `is_fraud`, `isFraud`, `label` hoặc `target` có thể để trống. Số tiền giữ nguyên đơn vị nguồn. Giao dịch có điểm **≥ ngưỡng** được đưa vào hàng đợi, trong đó điểm **≥ 0,85** mang mức Critical. Các chỉ số đánh giá chỉ dùng hàng có nhãn. AP (average precision) và các đường đánh giá cần đủ cả hai lớp.

Khi repo chưa có model huấn luyện, dropdown cung cấp **Pattern baseline · demo** và **Amount baseline · demo**. Đây là hai quy tắc cho điểm minh họa chưa hiệu chỉnh xác suất. Chúng không dùng nhãn khi chấm. Kết quả trên trang phản ánh đúng dataset đang mở, bao gồm cả khi chọn tập train.

Để dùng model thật, đặt pipeline sklearn đáng tin cậy của dự án (`.joblib`, `.pkl`, `.pickle`) trong `models/`, `src/models/` hoặc `artifacts/`. Pipeline cần có `predict_proba`, lớp gian lận `1` và thứ tự feature từ `feature_names_in_` hoặc bundle `{"pipeline": pipeline, "feature_names": [...]}`. Lưu cả scaler/encoder đã fit trong pipeline. Model XGBoost native (`.json` hoặc `.ubj`) cần tên feature và gói `xgboost` từ bộ requirements đầy đủ. Dashboard kiểm tra schema trước khi chấm.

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

After preparing the original files, run this from the repository root.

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

The shared CSVs support an amount-only comparison baseline. Use `SHARED_FEATURES` to select its inputs. The main experiments use the native features of each dataset and the same chronological windows. The files retain the original amount units, and the time axes have separate origins. The `V*` columns in ULB and IEEE-CIS represent different features.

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
