# December Research Supplement

[Release v0.2.0-full-research.2](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.2) contains the December 12–13 development work and two source kits. The [Full Research Release v0.2.0-full-research.1](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1) remains the download for the frozen four-model R1 registry.

| Asset | Contents |
| --- | --- |
| AI4LIFE-december-reports.tar.gz | Research PDF and illustrated PDF (December 13), authored LaTeX source and bibliography for both, and neural-training PDF (December 12). The LaTeX uses the course provider's template, obtained separately. |
| AI4LIFE-december-experiments.tar.gz | Selected published aggregates, reproducibility scripts, checks and configurations for December 12–13. Runners backed by restricted development inputs need separate authorized access. |
| AI4LIFE-december-sparkov-models.tar.gz | 33 unchanged Sparkov-development fitted checkpoints. See [the SHA-256 inventory](sparkov-models.json). |
| AI4LIFE-demo-web-source.tar.gz | Local React/FastAPI app, build instructions and test fixtures. |
| AI4LIFE-workbench-source.tar.gz | Local React/FastAPI app, Workbench Lab and large-table tools, build instructions and test fixtures. |

The PDFs and reports retain author credits and describe retrospective development. The binary supplement is based on the project-owned weights trained on the simulated [CC0 Sparkov source](https://www.kaggle.com/datasets/kartik2112/fraud-detection). The Workbench train and test UI fixtures are small partitions of the simulated development sample. The ULB and IEEE-CIS UI fixtures are synthetic. Raw competition data, transaction-level scores, private runtime bundles and final holdout are excluded.

Download the five archives and SHA256SUMS from the release linked above. From the asset directory use `shasum -a 256 -c SHA256SUMS` to verify all five archives before extraction. Each source kit includes a registry download reference and setup instructions.

Independent checks on macOS arm64 and Python 3.11.18 from extracted source kits reached 84 passing Demo Web tests and 123 passing Workbench tests. The December 12 table verifier and 30 aggregate comparisons from December 13 passed. These checks cover development evidence and local serving. The R1 thresholds remain frozen.

## Additional historical development objects

The [inventory](retained-development.json) identifies 69 distinct Joblib objects outside the first two releases. All 69 objects are available in [v0.2.0-full-research.3](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.3) as two archives containing 61 models and 8 shared preprocessors. Each path is a portable identifier. The 33 Sparkov checkpoints above are excluded from these counts.

| Dataset | Objects | Scope |
| --- | ---: | --- |
| ULB | 5 | MLP seeds 42, 43, 44 and two genuine-only autoencoders (32 and 78 epochs) |
| ULB | 3 | KAN-4 balanced logistic baseline and two CatBoost policy snapshots. Only the 1a3282e620d7821f CatBoost is pinned by the advanced results. |
| IEEE-CIS | 48 | Two MLP runs (initial and matched), four windows starting on days 121, 128, 135, 142, native and derived features, seeds 841–843. Each object includes Platt calibration and thresholds. |
| IEEE-CIS | 8 | Shared fitted preprocessors for the window and feature pairs. Both runs produced byte-identical copies. Fitted encoders retain category vocabularies. |
| IEEE-CIS | 5 | Three tabular MLPs and two genuine-only autoencoders |

The [original ULB checksum](ULB-SHA256SUMS) still matches the eight-object archive. Its outputs use the [MLG-ULB / Worldline database](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) with [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) for the contents. Only load trusted Joblib files.

The IEEE-CIS archive includes fitted category vocabularies. Obtain transaction data separately under the [competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules). Neither archive includes raw transactions, row-level scores or final holdout data. The R1 models and policies remain frozen.

### Check the two development archives

Use the [research environment](../../../requirements/README.md) with Python 3.11. Download both .3 archives into an empty directory. From the repository root, set the download path below and run the commands in a shell. Joblib can execute code, so only load trusted files.

```sh
set -e
REPO="$PWD"
cd /path/to/downloads
shasum -a 256 -c "$REPO/docs/research-public/december/DEVELOPMENT-SHA256SUMS"
tar -xzf AI4LIFE-ulb-development.tar.gz
tar -xzf AI4LIFE-ieee-development.tar.gz
python -B ulb-development/verify.py "$REPO"
python -B ieee-development/verify.py "$REPO"
```

The scripts run synthetic inputs through fitted models. They do not measure accuracy or reproduce historical benchmarks.
