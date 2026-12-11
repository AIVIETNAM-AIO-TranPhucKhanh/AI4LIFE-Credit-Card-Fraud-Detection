# AI4LIFE Full Research Release

The publication tag is `v0.2.0-full-research.1`. The CODEOWNER authorized the listed assets. Public downloads become available when the release is published. Check the [release list](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases) for a published entry before downloading. The existing integration RC2 remains the source distribution for the course.

Release order: merge PR #21, verify the exact accepted main commit and its hosted CI, create the tag from that commit, then publish the verified assets and checksums in the existing draft.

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

After the release entry lists `AI4LIFE-R1-frozen-registry.tar.gz` and `SHA256SUMS`, use these commands. Run from a checkout of that release tag. Activate Python 3.11. On macOS or Linux, install the applicable [hash lock](../requirements/README.md) with native OpenMP. On Windows, use [the Windows dependency instructions](../README.md#windows-powershell) and the PowerShell commands below.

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

The four-bundle archive, historical validation envelopes, 146 retained fitted objects and Sparkov development asset are authorized by the CODEOWNER. Check the published release asset list for availability. The [retained inventory](model-cards/retained-artifacts.json) covers baselines, optimization, ablation, sequence, hybrid, legacy pilot and R2 checkpoints. The release asset `AI4LIFE-retained-research.tar.gz` contains an `inventory.json` mapping exact digests to archive-relative object and metadata filenames. Verify the archive against `SHA256SUMS`. Companion metadata supplies model version, configuration and environment where available. Historical research artifacts can require the matching historical code and environment. The integrated dashboard uses its frozen registry contract.

The project's runnable notebook publication copies and aggregate tables are in source. The [historical snapshots](../notebooks/research/historical/README.md) preserve eligible original cells and aggregate outputs. Original outputs with transaction views, sensitive metadata, unreviewed embedded content or private paths require item-level clearance. Raw competition data is acquired from its provider rather than attached. The candidate Sparkov development asset excludes the official test file and keeps only the native model inputs and label. See [dataset attribution](ATTRIBUTION.md).

## Windows (PowerShell 5.1 or later)

Install the [Windows dependencies](../README.md#windows-powershell) first. Use a fresh destination for each download. The script validates the archive and every inner manifest entry before setting the registry environment.

```powershell
$ErrorActionPreference = 'Stop'
$ASSETS = if ($env:AI4LIFE_ASSET_ROOT) { $env:AI4LIFE_ASSET_ROOT } else { "$HOME\ai4life-artifacts\v0.2.0-full-research.1" }
$BASE = 'https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/download/v0.2.0-full-research.1'
$archive = 'AI4LIFE-R1-frozen-registry.tar.gz'
$null = New-Item -ItemType Directory -Force -Path $ASSETS
$stage = (New-Item -ItemType Directory -Path (Join-Path $ASSETS ([guid]::NewGuid().ToString()))).FullName

function Assert-ArtifactHash($File, $Expected) {
    if (!(Test-Path -LiteralPath $File -PathType Leaf)) { throw "Missing file: $File" }
    if ($Expected -notmatch '^[0-9a-fA-F]{64}$') { throw "Invalid checksum: $File" }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $File).Hash -ne $Expected) {
        throw "Checksum mismatch: $File"
    }
}

try {
    foreach ($name in @($archive, 'SHA256SUMS')) {
        curl.exe -fL "$BASE/$name" -o (Join-Path $stage $name)
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $name (exit $LASTEXITCODE)" }
        if (!(Test-Path -LiteralPath (Join-Path $stage $name) -PathType Leaf)) { throw "Missing download: $name" }
    }
    $entries = @(Select-String -LiteralPath (Join-Path $stage 'SHA256SUMS') -Pattern ("^[0-9a-fA-F]{64}  " + [regex]::Escape($archive) + '$'))
    if ($entries.Count -ne 1) { throw "Missing or duplicate checksum entry: $archive" }
    Assert-ArtifactHash (Join-Path $stage $archive) (($entries[0].Line -split '\s+', 2)[0])
    $r1 = (New-Item -ItemType Directory -Path (Join-Path $stage 'r1')).FullName
    tar.exe -xzf (Join-Path $stage $archive) -C $r1
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed (exit $LASTEXITCODE)" }
    $inner = Join-Path $r1 'SHA256SUMS'
    if (!(Test-Path -LiteralPath $inner -PathType Leaf)) { throw 'Missing inner SHA256SUMS' }
    $lines = @(Get-Content -LiteralPath $inner)
    if ($lines.Count -eq 0) { throw 'Empty inner SHA256SUMS' }
    $seen = @{}
    foreach ($line in $lines) {
        if ($line -notmatch '^([0-9a-fA-F]{64})  ((registry|historical-validation)/[a-zA-Z0-9_./-]+)$') { throw "Invalid manifest entry: $line" }
        $hash = $Matches[1]
        $name = $Matches[2]
        if ($name.Split('/') -contains '..' -or $seen.ContainsKey($name)) { throw "Unsafe or duplicate manifest entry: $name" }
        Assert-ArtifactHash (Join-Path $r1 $name) $hash
        $seen[$name] = $true
    }
    $requiredModels = @{
        'ulb' = @('opt-r1-ulb-platt')
        'sparkov' = @('opt-r1-sparkov-cold-platt', 'opt-r1-sparkov-history-platt')
        'ieee-cis' = @('opt-r1-ieee-cis-platt')
    }
    foreach ($dataset in $requiredModels.Keys) {
        foreach ($version in $requiredModels[$dataset]) {
            $required = @(
                "registry/$dataset/$version/estimator.joblib",
                "registry/$dataset/$version/metadata.json",
                "registry/$dataset/$version/metadata.sha256",
                "historical-validation/$dataset/$version-validation/comparison.json",
                "historical-validation/$dataset/$version-validation/data-manifest.json"
            )
            foreach ($name in $required) {
                if (!$seen.ContainsKey($name)) { throw "Missing checksum entry: $name" }
            }
        }
    }
    foreach ($item in (Get-ChildItem -LiteralPath $r1 -Recurse -File)) {
        if ($item.FullName -eq $inner) { continue }
        $relative = $item.FullName.Substring($r1.Length + 1).Replace('\', '/')
        if (!$seen.ContainsKey($relative)) { throw "Missing checksum entry: $relative" }
    }
} catch {
    Remove-Item -LiteralPath $stage -Recurse -Force
    throw
}

$env:AI4LIFE_FROZEN_RELEASE = '1'
$env:AI4LIFE_REGISTRY = Join-Path $r1 'registry'
$env:AI4LIFE_REPORTS = Join-Path $r1 'historical-validation'
python -m scripts.predict models
if ($LASTEXITCODE -ne 0) { throw "Model discovery failed (exit $LASTEXITCODE)" }
python -m streamlit run app.py --server.address 127.0.0.1
if ($LASTEXITCODE -ne 0) { throw "Dashboard failed (exit $LASTEXITCODE)" }
```

For the API in another activated PowerShell terminal, set the same three environment variables using the verified `$r1` directory, then run:

```powershell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE -ne 0) { throw "API failed (exit $LASTEXITCODE)" }
```
