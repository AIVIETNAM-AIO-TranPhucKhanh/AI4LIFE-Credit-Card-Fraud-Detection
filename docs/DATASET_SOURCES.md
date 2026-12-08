# Dataset sources and preparation

Run the [synthetic quickstart](COURSE_QUICKSTART.md) with the public source first. For a real run, the Data Owner provides the source revision, approved development manifest, and SHA-256 via a trusted channel. Keep raw data and generated predictions in approved local storage. See [Attribution](ATTRIBUTION.md) and [Team Development Protocol](TEAM_DEVELOPMENT_PROTOCOL.md).

| Dataset | Acquisition and development scope |
|---|---|
| ULB | [MLG-ULB / Worldline](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). R1 uses the pinned historical chronological protocol. Team v3 separates development on day one from the reserved split. |
| Sparkov | [Kartik Shenoy on Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection). R2 uses only the pinned official training file. Team v3 has a separate contract. |
| IEEE-CIS | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection). Accept the competition rules in the authorized account. R1 and R2 reported the transaction-only development protocol. |
| S6E11 | [Kaggle competition](https://www.kaggle.com/competitions/playground-series-s6e11). Producer and consumer use development stratification. The project delivery includes synthetic integration evidence. |
| CardHistory-Fraud | [Toloka / Hugging Face](https://huggingface.co/datasets/toloka/CardHistory-Fraud). Follow the dataset access terms and exact revision in the producer. The project delivery includes synthetic integration evidence. |

The acquisition and split tools in [Dataset manifest v3](Dataset-manifest.md) are for the Data Owner or a delegated custody environment. Analysts consume pinned development inputs via the documented catalog. See [R2 research setup](../research/r2/README.md) for the separate Sparkov and IEEE-CIS paths.
