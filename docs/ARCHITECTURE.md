# Kiến trúc Core integration RC1

```mermaid
flowchart LR
    A[Custodian-pinned development catalog] --> B[Clock, IDs, schema and labels]
    B --> C[Native FeatureSession]
    C --> D[Core training]
    D --> E[Immutable local Registry]
    F[Private frozen registry + pinned release manifest] --> G[Read-only frozen Registry]
    E --> H[ScoringSession]
    G --> H
    H --> I[CLI single batch replay]
    H --> J[FastAPI]
    J --> K[Core Streamlit]
    C --> L[Evaluation on validation]
    H --> L
    L --> M[Comparison JSON]
    M --> N[Ranking validation and report plots]
    M --> O[Explicit operational policy criteria]
```

| Layer | Source | Trách nhiệm |
|---|---|---|
| Ingestion | `src/preprocessing/catalog.py`, `development.py`, `source_identity.py` | Catalog được pin ngoài file, hash và clock guards, hoặc loader lịch sử có SHA. |
| Preprocessing/features | `src/features/native.py`, `ieee_native.py` và pipelines fitted | Raw schema, ordered features, state Sparkov strict-past, optional nullable IEEE. |
| Training/adapters | `src/training/core.py`, `src/models/{research,anomaly,lightgbm_input}.py`, `scripts/train.py` | Fit bundle local mới trên dev, chọn threshold legacy Core, ghi riêng immutable version. |
| Research | `scripts/benchmark_*`, `research/optimization/`, `config/finalization.json` | Các protocol và utilities lịch sử, paths trỏ source/aggregates đã được quyền. |
| Evaluation/report | `src/evaluation/core.py`, `report_contract.py`, `comparison_report.py`, `metric_plots.py` | Đánh giá fixed threshold và Top-K theo đúng cohort; report, plots và gate. |
| Calibration/policy | `src/models/calibration.py`, `src/pipeline/inference.py` | Platt wrapper, finite score validation và `score >= threshold`. |
| Registry | `src/models/registry.py`, `config/frozen-release.json` | Immutable local versions, external custody, per-bundle identity và read-only mode. |
| Interfaces | `scripts/predict.py`, `src/api/app.py`, `dashboard/app.py` | Local CLI, HTTP API và dashboard client. |
| CI | `.github/workflows/ci.yml`, `tests/`, `verification/` | Synthetic source tests cho Ubuntu. Các private probes chạy riêng ở host có quyền. |

```mermaid
sequenceDiagram
    participant U as CLI/API
    participant R as Frozen Registry
    participant F as FeatureSession
    participant M as Base estimator + Platt
    U->>R: dataset và explicit version
    R->>R: verify pinned metadata và estimator hashes
    U->>F: Raw native inputs và prior history
    F->>M: Ordered feature frame
    M-->>U: risk_score
    U-->>U: So sánh score >= threshold và ghi review flag
```

Core Streamlit dùng HTTP contract chung. Dashboard #12 và plot #14 giữ team entrypoints riêng trong PR. Hai đường có thể dùng cùng source/manifest contracts sau nghiệm thu integration.
