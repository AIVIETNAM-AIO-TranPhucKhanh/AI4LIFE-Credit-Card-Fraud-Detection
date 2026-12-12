# December Research Supplement

Proposed release **v0.2.0-full-research.2** contains the December 12–13 development work and two source kits. The [Full Research Release v0.2.0-full-research.1](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1) remains the download for the frozen four-model R1 registry.

| Asset | Contents |
| --- | --- |
| AI4LIFE-december-reports.tar.gz | Research PDF and illustrated PDF (December 13), authored LaTeX source and bibliography for both, and neural-training PDF (December 12). The LaTeX uses the course provider's template, obtained separately. |
| AI4LIFE-december-experiments.tar.gz | Selected published aggregates, reproducibility scripts, checks and configurations for December 12–13. Runners backed by restricted development inputs need separate authorized access. |
| AI4LIFE-december-sparkov-models.tar.gz | 33 unchanged Sparkov-development fitted checkpoints. See [the SHA-256 inventory](sparkov-models.json). |
| AI4LIFE-demo-web-source.tar.gz | Local React/FastAPI app, build instructions and test fixtures. |
| AI4LIFE-workbench-source.tar.gz | Local React/FastAPI app, Workbench Lab and large-table tools, build instructions and test fixtures. |

The PDFs and reports retain author credits and describe retrospective development. The binary supplement is based on the project-owned weights trained on the simulated [CC0 Sparkov source](https://www.kaggle.com/datasets/kartik2112/fraud-detection). The Workbench train and test UI fixtures are small partitions of the simulated development sample. The ULB and IEEE-CIS UI fixtures are synthetic. Raw competition data, transaction-level scores, private runtime bundles and final holdout are excluded.

Download links for the supplement become available after maintainer review and release publication. From the asset directory use `shasum -a 256 -c SHA256SUMS` to verify all five archives before extraction. Each source kit includes a registry download reference and setup instructions.

Independent checks on macOS arm64 and Python 3.11.18 from extracted source kits reached 84 passing Demo Web tests and 123 passing Workbench tests. The December 12 table verifier and 30 aggregate comparisons from December 13 passed. These checks cover development evidence and local serving. The R1 thresholds remain frozen.
