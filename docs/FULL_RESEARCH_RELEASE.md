# AI4LIFE Full Research Release

The proposed tag is `v0.2.0-full-research.1`. Check the [release list](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases) for a published entry before downloading. The existing integration RC2 remains the source distribution for the course.

## Research catalogue

| R1 model family | Registry version | Validation scope |
|---|---|---|
| [ULB Random Forest](model-cards/ulb.md) | `opt-r1-ulb-platt` | Chronological development, with predictor-overlap quarantine |
| [Sparkov Cold MLP](model-cards/sparkov-cold.md) | `opt-r1-sparkov-cold-platt` | Official train, retrospective validation |
| [Sparkov History XGBoost](model-cards/sparkov-history.md) | `opt-r1-sparkov-history-platt` | Same Sparkov validation cohort, with earlier card events |
| [IEEE-CIS CatBoost](model-cards/ieee-cis.md) | `opt-r1-ieee-cis-platt` | Transaction-table development |

All four bundles use Platt calibration and their original inclusive cutoff. The [frozen manifest](../config/frozen-release.json) pins the metadata, estimator and exact threshold. [Validation metrics](model-cards/r1-validation.json) contain aggregates from the sealed R1 records.

- [R1 optimization runners](../research/optimization/), [decision configuration](../config/optimization-r1.json) and [search grid](../config/optimization-grid-r1.json)
- [R2 runners, protocols and figures](../research/r2/), including feature ablation, paired analysis, category outage and weak labels
- [Notebook catalogue](../notebooks/research/README.md) and [aggregate inputs](../notebooks/research/aggregate/manifest.json)
- [Data contracts](DATA_AND_FEATURE_CONTRACTS.md), [inference API](INFERENCE_CONTRACT.md) and [dataset acquisition](DATASET_SOURCES.md)

## Run the four fitted bundles

After the release entry lists `AI4LIFE-R1-frozen-registry.tar.gz` and `SHA256SUMS`, use these commands. Run from a checkout of that release tag. Activate Python 3.11 and install the applicable [hash lock](../requirements/README.md). Use the test lock for dashboard and API, plus native OpenMP as described there.

```sh
ASSETS="${AI4LIFE_ASSET_ROOT:-$HOME/ai4life-artifacts/v0.2.0-full-research.1}"
BASE=https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/download/v0.2.0-full-research.1
mkdir -p "$ASSETS"
curl -fL "$BASE/AI4LIFE-R1-frozen-registry.tar.gz" -o "$ASSETS/AI4LIFE-R1-frozen-registry.tar.gz"
curl -fL "$BASE/SHA256SUMS" -o "$ASSETS/SHA256SUMS"
(
  cd "$ASSETS"
  grep '  AI4LIFE-R1-frozen-registry.tar.gz$' SHA256SUMS | shasum -a 256 -c -
)
mkdir "$ASSETS/r1"
tar -xzf "$ASSETS/AI4LIFE-R1-frozen-registry.tar.gz" -C "$ASSETS/r1"
(cd "$ASSETS/r1" && shasum -a 256 -c SHA256SUMS)
export AI4LIFE_FROZEN_RELEASE=1
export AI4LIFE_REGISTRY="$ASSETS/r1/registry"
export AI4LIFE_REPORTS="$ASSETS/r1/historical-validation"
python -m scripts.predict models
python -m streamlit run app.py --server.address 127.0.0.1
```

In another shell with the same environment, run `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000`. Use `GET /models` for discovery and `POST /predict` with the [inference contract](INFERENCE_CONTRACT.md). Load serialized estimators only from a verified project release. The registry verifier independently checks each model against the pinned source manifest.

The dashboard lists sealed historical validation reports. Development transactions require an approved catalog and pin. For Sparkov, obtain the pinned official train file with `python -m scripts.prepare_core_data --dataset sparkov --data-dir "$DATA_ROOT"` in the authorized local storage. Keep the official test file out of the catalog. If the release lists `AI4LIFE-Sparkov-development.tar.gz`, verify it against `SHA256SUMS`, extract it outside the checkout, and configure the dashboard using the catalog bundled in that asset. For IEEE-CIS, get access from Kaggle under the competition terms. Keep the project final holdout gated for every dataset. Linux Sparkov Cold exact-digest verification remains a known failure.

## Distribution status

The four-bundle archive and the retained experiment inventory are under publication review. The [retained inventory](model-cards/retained-artifacts.json) covers baselines, optimization, ablation, sequence, hybrid, legacy pilot and R2 checkpoints. Release assets will identify which weights and runtime contracts were approved. Historical research artifacts can require the matching historical code and environment. The integrated dashboard uses its frozen registry contract.

The project's notebook publication copies and aggregate tables are already in source. Original outputs with transaction views, sensitive metadata, unreviewed embedded content or private paths require item-level clearance. Raw competition data is acquired from its provider rather than attached. The candidate Sparkov development asset excludes the official test file and keeps only the native model inputs and label. See [dataset attribution](ATTRIBUTION.md).
