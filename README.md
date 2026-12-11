# AI4LIFE Core Engine · v0.2.0-integration-rc2

Chấm điểm rủi ro giao dịch và đưa ra quyết định `normal_processing` hoặc `manual_review` theo đúng model version. Repo hợp nhất pipeline dữ liệu, Core, API và dashboard cùng các thí nghiệm ULB, Sparkov và IEEE-CIS. Nghiên cứu gốc giữ ở archive riêng tư `v0.2.0-research.1-freeze.1`.

[Thực hành từ source sạch](docs/COURSE_QUICKSTART.md) với catalog giả lập, train, đánh giá, CLI, API và dashboard.

| Dataset | Native feature profile | Frozen model version |
|---|---|---|
| ULB | `ulb-native-v1` | `opt-r1-ulb-platt` · Random Forest + Platt |
| Sparkov, một giao dịch | `sparkov-cold-v1` | `opt-r1-sparkov-cold-platt` · MLP + Platt |
| Sparkov, có lịch sử | `sparkov-history-v2` | `opt-r1-sparkov-history-platt` · XGBoost + Platt |
| IEEE-CIS transaction | `ieee-cis-native-v1` | `opt-r1-ieee-cis-platt` · CatBoost + Platt |

## Kết quả development và hướng dẫn nghiên cứu

Bốn model fitted và checksum đã có trên [Full Research Release `v0.2.0-full-research.1`](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1). Dùng [hướng dẫn tải và chạy](docs/FULL_RESEARCH_RELEASE.md) để khởi động CLI, API và dashboard. Xem [báo cáo, slide và hồ sơ freeze R1](docs/research-public/README.md).

Bốn ứng viên được giữ dựa trên chất lượng xếp hạng, tải review, phạm vi feature khi phục vụ và khả năng tái lập. Sparkov Cold chấm một giao dịch theo dữ liệu hiện tại. History có thêm các giao dịch cùng thẻ xảy ra trước thời điểm chấm.

- Trên 79.593 giao dịch Sparkov cùng cohort, thêm lịch sử vào LightGBM 15 lá tăng mean-fold AP 0,0990. R1 History vẫn cao hơn ứng viên R2 tốt nhất trên đúng các giao dịch đó.
- IEEE-CIS dùng bốn tuần theo thời gian. Thêm tám feature transaction-only tăng mean AP CatBoost khoảng 0,00547, thấp hơn mức 0,01 định trước.
- Đọc [notebook, giáo trình và bảng aggregate](notebooks/research/README.md), [protocol và kết quả R2](research/r2/README.md), [nguồn dữ liệu](docs/DATASET_SOURCES.md) và [giới hạn](docs/KNOWN_LIMITATIONS.md). Kết quả thuộc development hồi cứu. Exact digest Sparkov Cold trên Linux vẫn fail.

## Cài source sạch

Chạy từ thư mục candidate, Python **3.11**. Trên macOS arm64, dùng runtime **libomp** tương thích. Trên Linux dùng glibc ≥ 2.28 và `libgomp1`. Trên Windows xem [mục riêng bên dưới](#windows-powershell). Chọn đúng lock cho hệ điều hành/kiến trúc trong [requirements](requirements/README.md). Ví dụ macOS arm64 chạy đủ tests/API/UI/research notebooks.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements/locks/research-macos-arm64-py311.txt
python -m pip check
python -m ruff check .
python -m pytest -q -ra
```

Cho inference CLI, chỉ cài lock `inference-*`. Dùng lock `test-*` cho API, dashboard, visualization và regression. Cài source không yêu cầu registry hay data private. Regression mặc định dùng dữ liệu synthetic. [Dependency strategy](requirements/README.md)

### Windows (PowerShell)

Chưa có lock có hash cho Windows. Cài theo pin trực tiếp trong `requirements/research.txt`; mọi gói đều có wheel `win_amd64` và đã bao gồm OpenMP, nên không cần cài `libomp`/`libgomp`. Nếu máy chưa có Python 3.11, dùng [uv](https://docs.astral.sh/uv/) để cài theo user, không cần quyền admin.

```powershell
uv python install 3.11
uv venv --python 3.11 --seed .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements/research.txt
python -m pip check
python -m ruff check .
$env:MPLBACKEND = "Agg"; python -m pytest -q -ra
```

- Trên Windows, `research.txt` cài kèm Torch 2.9.1 bản CPU cho các test và notebook sequence.
- Bốn test kiểm chặn symlink sẽ skip nếu Windows chưa bật **Developer Mode** (Settings → System → For developers), vì tạo symlink cần quyền này. Bật lên để chạy đủ.
- Cú pháp biến môi trường khác bash: thay `export X=...` bằng `$env:X = "..."`. Bash `X=1 python ...` chỉ đặt biến cho một lệnh, còn `$env:X` giữ biến cho cả phiên PowerShell. Với khóa an toàn như `AI4LIFE_ENABLE_HISTORICAL_ACQUISITION`, đặt biến trong `try` và trả lại giá trị cũ trong `finally` như [hướng dẫn Data Owner](docs/Dataset-manifest.md#đọc-tập-và-bảo-vệ-holdout). Ví dụ PowerShell đầy đủ nằm trong [Course Quickstart](docs/COURSE_QUICKSTART.md).

## Dùng bốn bundle frozen

Phục hồi archive có quyền theo [Model Registry Guide](docs/MODEL_REGISTRY_GUIDE.md). Dùng SHA từ kênh custody của Owner. Trỏ registry vào thư mục release đã phục hồi và bật frozen mode.

```sh
export AI4LIFE_REGISTRY="$RESTORED/payload/repo/experiments/optimization-r1/release-registry"
export AI4LIFE_FROZEN_RELEASE=1
python -m scripts.predict models
python -m scripts.predict single --dataset ulb --version opt-r1-ulb-platt --input /path/to/unlabelled-ulb.json
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Dashboard ở terminal khác cùng venv. API chỉ kết nối loopback theo ví dụ. `GET /models` liệt kê metadata, `POST /predict` nhận dataset/version/transaction và history nếu cần, `POST /predict/batch` chấm độc lập, `POST /predict/csv?replay=true` phát lại stream.

```sh
AI4LIFE_API_PORT=8000 python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

[Inference Contract](docs/INFERENCE_CONTRACT.md) có JSON, batch/replay, errors và ý nghĩa score. Để chạy smoke cho cả bốn profile qua CLI/API/UI, dùng `python -m verification.verify_serving --registry "$AI4LIFE_REGISTRY"`.

## Train/evaluate với catalog development

Dùng catalog SHA được custodian cung cấp cho hai projection development. Đây là đường chọn mặc định trong hướng dẫn team. Đặt output và registry cho run mới ở đường dẫn riêng.

```sh
python -m scripts.train --dataset ulb --catalog "$CATALOG" --catalog-sha256 "$CATALOG_SHA" \
  --run-id local-example --model logistic --registry "$TRAIN_REGISTRY" --reports "$REPORTS"
AI4LIFE_FROZEN_RELEASE=0 python -m scripts.evaluate --dataset ulb --catalog "$CATALOG" \
  --catalog-sha256 "$CATALOG_SHA" --registry "$TRAIN_REGISTRY" --version local-example-logistic \
  --comparison-output "$REPORTS/evaluation.json"
python -m scripts.check_comparison_report --report "$REPORTS/evaluation.json"
python -m scripts.plot_metrics --report "$REPORTS/evaluation.json" --output-dir "$REPORTS/figures"
```

Policy gate dùng `--criteria` có profile, version, artifact, cohort và floors do team cung cấp. Bản synthetic trong `tests/fixtures/synthetic` dùng để kiểm hợp đồng. Với nghiên cứu lịch sử, [Reproducibility Guide](docs/REPRODUCIBILITY_GUIDE.md) chỉ nguồn, các biến cấu hình và lệnh aggregate replay. Train CLI bị chặn ghi vào directory có phiên bản frozen.

## Tra cứu để tích hợp

- [Architecture](docs/ARCHITECTURE.md), [Data and Feature Contracts](docs/DATA_AND_FEATURE_CONTRACTS.md), [Registry](docs/MODEL_REGISTRY_GUIDE.md), [Inference](docs/INFERENCE_CONTRACT.md).
- [Integration Handoff](docs/INTEGRATION_HANDOFF.md), [Known Limitations](docs/KNOWN_LIMITATIONS.md) và [Changelog](CHANGELOG.md).
- Đọc [Nguồn và phạm vi phân phối](docs/ATTRIBUTION.md) để xác định tài liệu, nguồn dữ liệu và quyền truy cập cần thiết.

## Repository cho bài nộp

- `src/`, `scripts/` chứa Core, train/evaluate/serve và catalog. [Data Pipeline và manifest v3](docs/Dataset-manifest.md).
- `app.py` là dashboard tích hợp sau #17. `dashboard/app.py` chấm điểm qua API local.
- `notebooks/` có bài thực hành synthetic. `tests/` và `.github/workflows/ci.yml` kiểm hợp đồng.

Đóng góp theo các PR Data Pipeline #12, CI #13, Visualization #14, Core #15 và Dashboard #17. Xem phần quyền truy cập dữ liệu trước khi dùng benchmark.

## Nghiên cứu development

[Notebook phân tích](notebooks/research/README.md) và [mã, giao thức và aggregate R2](research/r2/README.md). Số liệu là kết quả development. Real-data replay sử dụng inputs do custodian cấp.
