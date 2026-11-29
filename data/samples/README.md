# Small fraud dataset samples

These CSVs are random samples created with seed 42 for pipeline checks. The rows are sorted by transaction time.

| File | Rows | Fraud rows | Source |
| --- | ---: | ---: | --- |
| `sparkov/fraudTrain.csv` | 25,000 | 148 | [Sparkov train](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| `sparkov/fraudTest.csv` | 10,000 | 32 | [Sparkov test](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| `ulb/creditcard.csv` | 25,000 | 42 | [ULB–Worldline Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |

The Sparkov samples contain simulated transactions from Kartik Shenoy's dataset, released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The ULB sample contains information from the Credit Card Fraud Detection database collected and analyzed by the Machine Learning Group at ULB and Worldline. This database sample is available under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/). The individual contents are available under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/). [Source license metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud)

Prepare IEEE-CIS locally with the repo script after accepting the [Kaggle competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules).
