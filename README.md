# AI4LIFE

**Nghiên cứu phát hiện gian lận thẻ tín dụng**

[![Tải AI4LIFE-FINAL.zip](docs/assets/download-final.svg)](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/download/v0.2.0-full-research.3/AI4LIFE-FINAL.zip) &nbsp; [![Tải tệp kiểm tra SHA-256](docs/assets/download-sha256.svg)](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/download/v0.2.0-full-research.3/AI4LIFE-FINAL.zip.sha256)

**Trọn bộ · 546,4 MiB** · Mã nguồn, mô hình, notebook, báo cáo, Demo Web và Workbench.<br>
Sau khi giải nén, mở `00-BAT-DAU.md` để cài đặt và chạy thử.

AI4LIFE chấm điểm rủi ro giao dịch và áp dụng ngưỡng của từng phiên bản mô hình để tiếp tục xử lý hoặc chuyển sang kiểm tra thủ công. Bạn có thể chạy thử bằng dữ liệu mô phỏng, tải mô hình đã huấn luyện hoặc xem bằng chứng nghiên cứu trên ULB, Sparkov và IEEE-CIS.

[![CI trên main](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/actions/workflows/ci.yml)

## Bắt đầu

| Bạn muốn | Mở ở đây |
| --- | --- |
| **Chạy thử từ đầu** | [Quickstart với dữ liệu mô phỏng](docs/COURSE_QUICKSTART.md) |
| **Chạy 4 mô hình R1** | [Tải registry và checksum](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1) · [Hướng dẫn CLI, API và dashboard](docs/FULL_RESEARCH_RELEASE.md) |
| **Tải các mô hình thử nghiệm** | [8 tệp ULB và 61 tệp IEEE-CIS](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.3) · [Hướng dẫn kiểm tra](docs/research-public/december/README.md) |
| **Tải báo cáo và ứng dụng** | [PDF, LaTeX, Demo Web, Workbench và 33 checkpoint Sparkov](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.2) |
| **Đọc và kiểm chứng nghiên cứu** | [Báo cáo, slide và hồ sơ freeze](docs/research-public/README.md) · [Notebook và số liệu tổng hợp](notebooks/research/README.md) |

## Hệ thống hoạt động thế nào

```mermaid
flowchart LR
    A["Giao dịch"] --> B["Kiểm tra dữ liệu<br/>và tạo đặc trưng"]
    B --> C["Mô hình đã hiệu chuẩn"]
    C --> D{"Điểm đạt ngưỡng?"}
    D -->|Có| E["Kiểm tra thủ công"]
    D -->|Không| F["Xử lý thông thường"]
```

CLI, REST API và dashboard cùng dùng hợp đồng inference. Mỗi kết quả gắn với phiên bản mô hình và ngưỡng đã áp dụng. [Kiến trúc](docs/ARCHITECTURE.md) · [Hợp đồng inference](docs/INFERENCE_CONTRACT.md)

## Bốn mô hình R1

| Dữ liệu | Mô hình | Hồ sơ |
| --- | --- | --- |
| ULB | Random Forest + Platt | [Model card](docs/model-cards/ulb.md) |
| Sparkov Cold | MLP + Platt | [Model card](docs/model-cards/sparkov-cold.md) |
| Sparkov History | XGBoost + Platt | [Model card](docs/model-cards/sparkov-history.md) |
| IEEE-CIS | CatBoost + Platt | [Model card](docs/model-cards/ieee-cis.md) |

Sparkov Cold dùng thông tin của giao dịch hiện tại. Sparkov History dùng thêm các giao dịch cùng thẻ xảy ra trước thời điểm chấm. Xem [manifest R1](config/frozen-release.json) để đối chiếu feature profile, phiên bản, ngưỡng và hash của từng bundle.

## Kết quả nghiên cứu

- **Sparkov.** Trên cùng 79.593 giao dịch, thêm lịch sử vào LightGBM 15 lá tăng AP trung bình qua các fold thêm 0,0990. XGBoost History R1 vẫn đạt AP cao hơn ứng viên R2 tốt nhất.
- **IEEE-CIS.** Trên bốn tuần đánh giá, tám đặc trưng bổ sung từ bảng giao dịch tăng AP trung bình của CatBoost khoảng 0,00547, dưới mức 0,01 đặt trước.

> [!NOTE]
> Kết quả thuộc phạm vi development hồi cứu. Final holdout vẫn khóa. Sparkov Cold trên Linux chưa đạt xác minh digest chính xác. [Giao thức và kết quả R2](research/r2/README.md) · [Giới hạn](docs/KNOWN_LIMITATIONS.md)

## Cài source sạch

Chạy từ thư mục gốc của repository với Python **3.11**. Trên macOS arm64, dùng runtime **libomp** tương thích. Trên Linux dùng glibc ≥ 2.28 và `libgomp1`. Trên Windows xem [mục riêng bên dưới](#windows-powershell). Chọn đúng lock cho hệ điều hành/kiến trúc trong [requirements](requirements/README.md). Ví dụ macOS arm64 chạy đủ tests/API/UI/research notebooks.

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

Tải, kiểm checksum và giải nén registry công khai theo [hướng dẫn Full Research Release](docs/FULL_RESEARCH_RELEASE.md). Đặt `R1_DIR` thành đường dẫn thư mục chứa registry đã giải nén.

```sh
export AI4LIFE_REGISTRY="$R1_DIR/registry"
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

## Cấu trúc repository

| Thư mục | Nội dung |
| --- | --- |
| `src/`, `scripts/` | Xử lý dữ liệu, tạo đặc trưng, huấn luyện, đánh giá và inference |
| `dashboard/`, `app.py` | Dashboard chấm điểm qua API local và giao diện tích hợp |
| `notebooks/`, `research/` | Bài thực hành mô phỏng, notebook nghiên cứu và giao thức thí nghiệm |
| `tests/`, `.github/workflows/` | Kiểm thử hợp đồng, notebook, báo cáo và CI |

[Hợp đồng dữ liệu và feature](docs/DATA_AND_FEATURE_CONTRACTS.md) · [Nguồn dữ liệu](docs/DATASET_SOURCES.md) · [Ghi công và phạm vi phân phối](docs/ATTRIBUTION.md) · [Changelog](CHANGELOG.md)
