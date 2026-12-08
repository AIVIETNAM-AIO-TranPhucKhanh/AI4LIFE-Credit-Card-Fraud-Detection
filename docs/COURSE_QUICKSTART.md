# Thực hành AI4LIFE Core

Bài thực hành dùng 80 giao dịch ULB giả lập và một model Logistic Regression fit tại máy. Catalog có 40 dòng train và 40 dòng validation theo thứ tự thời gian. Nhãn giả lập giúp kiểm tra luồng chạy. AP, recall và workload của bài này chỉ mô tả mẫu giả lập.

## 1. Cài môi trường

Chạy từ thư mục gốc của repo bằng Python 3.11. Trên macOS arm64, chuẩn bị `libomp`. Trên Linux Debian/Ubuntu, dùng `libgomp1` và glibc ≥ 2.28. Xem hướng dẫn runtime và các lock trong [Dependency Strategy](../requirements/README.md).

| Nền tảng | Lock cho toàn bộ bài thực hành |
|---|---|
| macOS arm64 | `test-macos-arm64-py311.txt` |
| Linux x86_64 | `test-linux-x86_64-py311.txt` |
| Linux aarch64 | `test-linux-aarch64-py311.txt` |

Ví dụ trên macOS arm64. Đổi tên lock theo bảng nếu dùng Linux.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements/locks/test-macos-arm64-py311.txt
python -m pip check
```

Trên Windows, cài theo [mục Windows trong README](../README.md#windows-powershell), rồi làm theo [phần PowerShell](#chạy-bằng-powershell-trên-windows) ở cuối trang thay cho các khối `sh`.

## 2. Tạo dữ liệu, train và kiểm báo cáo

Giữ terminal này cho các bước CLI và khởi động API. Chọn thư mục mới cho mỗi lượt thực hành. `CATALOG_SHA` nhận SHA-256 của catalog vừa tạo trên máy. Với dữ liệu thật, nhận pin qua kênh độc lập từ custodian.

```sh
DEMO_ROOT="$(mktemp -d)"
DEMO_ROOT="$(cd "$DEMO_ROOT" && pwd -P)"
DEMO="$DEMO_ROOT/demo"
CATALOG_SHA="$(python -m scripts.make_course_demo --output "$DEMO")"
export AI4LIFE_FROZEN_RELEASE=0
export AI4LIFE_REGISTRY="$DEMO/registry"

python -m scripts.train --dataset ulb --catalog "$DEMO/catalog.json" \
  --catalog-sha256 "$CATALOG_SHA" --run-id course-demo --model logistic \
  --registry "$AI4LIFE_REGISTRY" --reports "$DEMO/reports"
python -m scripts.evaluate --dataset ulb --catalog "$DEMO/catalog.json" \
  --catalog-sha256 "$CATALOG_SHA" --registry "$AI4LIFE_REGISTRY" \
  --version course-demo-logistic --comparison-output "$DEMO/evaluation.json"
python -m scripts.check_comparison_report --report "$DEMO/evaluation.json"
MPLBACKEND=Agg python -m scripts.plot_metrics --report "$DEMO/evaluation.json" \
  --output-dir "$DEMO/figures"
```

Train đăng ký `course-demo-logistic` và ghi `reports/ulb/course-demo/comparison.json`. Evaluate đọc lại model và ngưỡng đã đăng ký rồi đánh giá lại validation. Kiểm cấu trúc report bằng lệnh trên. Operational acceptance cần thêm policy criteria được phê duyệt. Mở `figures/metrics-summary.png` và `figures/fixed-policy.png` để đối chiếu xếp hạng offline với số giao dịch đưa vào hàng chờ review tại ngưỡng cố định.

## 3. Chấm một giao dịch hoặc một CSV

```sh
python -m scripts.predict models
python -m scripts.predict single --dataset ulb --version course-demo-logistic \
  --input "$DEMO/single.json"
python -m scripts.predict batch --dataset ulb --version course-demo-logistic \
  --input "$DEMO/batch.csv" --output "$DEMO/decisions.csv"
printf 'Thư mục demo: %s\n' "$DEMO"
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Ở terminal khác, gán `DEMO` bằng đường dẫn vừa in để gọi cùng model qua HTTP.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/models
curl -fsS -H 'Content-Type: application/json' --data-binary @"$DEMO/request.json" \
  http://127.0.0.1:8000/predict
```

So sánh `model_version`, `risk_score`, `applied_threshold` và `decision` giữa CLI và HTTP. Lô CSV trả ba quyết định. Xem schema, streaming replay và lỗi ở [Inference Contract](INFERENCE_CONTRACT.md).

## 4. Mở dashboard

Giữ API chạy. Trong terminal thứ hai, từ thư mục repo, kích hoạt lại venv rồi chạy:

```sh
. .venv/bin/activate
AI4LIFE_API_PORT=8000 python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Mở `http://127.0.0.1:8501`. Chọn `ulb`, `course-demo-logistic` và `Single transaction`. Dán nội dung `single.json` rồi bấm **Score**. Chế độ **Batch CSV** nhận `batch.csv`. API và dashboard dùng loopback trong bài thực hành.

## Đọc tiếp

- Bảng [model version và feature profile](../README.md) mô tả bốn bundle R1. Sparkov Cold dùng từng giao dịch. Sparkov History yêu cầu các sự kiện trước giao dịch đích hoặc replay theo thứ tự. IEEE-CIS dùng bảng transaction. Quy trình truy cập bundle nằm trong [Model Registry Guide](MODEL_REGISTRY_GUIDE.md).
- Mở [notebook synthetic](../notebooks/01-synthetic-core.ipynb) bằng Jupyter hoặc chạy `python -m verification.verify_course_notebook` trong môi trường test lock. Các [notebook nghiên cứu 03–13](../notebooks/research/README.md) chạy với dữ liệu giả lập và bảng aggregate trong checkout này. Việc khôi phục notebook gốc, output lịch sử và bundle fitted theo [Reproducibility Guide](REPRODUCIBILITY_GUIDE.md) cần quyền riêng.
- Xem [Changelog](../CHANGELOG.md) cho lịch sử source candidate. [Known Limitations](KNOWN_LIMITATIONS.md) ghi phạm vi retrospective development, yêu cầu về artifact và production readiness. Linux AMD64 từng ghi nhận digest score Sparkov Cold khác khi đối chiếu với frozen reference. Chênh lệch này nằm ngoài phạm vi ULB synthetic của bài thực hành.

## Dashboard tích hợp của nhóm

Dùng lại `DEMO`, `CATALOG_SHA` và `AI4LIFE_REGISTRY` từ phần 2. Xuất báo cáo validation và mở trang Model Comparison.

```sh
python -m scripts.evaluate --dataset ulb --catalog "$DEMO/catalog.json" \
  --catalog-sha256 "$CATALOG_SHA" --registry "$AI4LIFE_REGISTRY" \
  --version course-demo-logistic --dashboard-reports "$DEMO/dashboard-reports"
AI4LIFE_REPORTS="$DEMO/dashboard-reports" python -m streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8502
```

Mở `http://127.0.0.1:8502` để xem đường precision–recall và số cảnh báo ở ngưỡng đã đăng ký. Với 40 dòng validation của bài này, cả hai mức ngân sách đều cho K = 0. Khi dùng dữ liệu thật, lấy pin độc lập theo [hướng dẫn tích hợp](INTEGRATION_HANDOFF.md).

## Chạy bằng PowerShell trên Windows

Các bước giống phần 2–4. Chỉ khác cách tạo thư mục tạm, cách gán biến môi trường và ký tự xuống dòng giữa các tham số.

```powershell
.\.venv\Scripts\Activate.ps1
$DEMO_ROOT = New-Item -ItemType Directory (Join-Path $env:TEMP ("ai4life-" + [guid]::NewGuid()))
$DEMO = Join-Path $DEMO_ROOT.FullName "demo"
$CATALOG_SHA = python -m scripts.make_course_demo --output $DEMO
$env:AI4LIFE_FROZEN_RELEASE = "0"
$env:AI4LIFE_REGISTRY = "$DEMO\registry"
$env:MPLBACKEND = "Agg"

python -m scripts.train --dataset ulb --catalog "$DEMO\catalog.json" `
  --catalog-sha256 $CATALOG_SHA --run-id course-demo --model logistic `
  --registry $env:AI4LIFE_REGISTRY --reports "$DEMO\reports"
python -m scripts.evaluate --dataset ulb --catalog "$DEMO\catalog.json" `
  --catalog-sha256 $CATALOG_SHA --registry $env:AI4LIFE_REGISTRY `
  --version course-demo-logistic --comparison-output "$DEMO\evaluation.json"
python -m scripts.check_comparison_report --report "$DEMO\evaluation.json"
python -m scripts.plot_metrics --report "$DEMO\evaluation.json" --output-dir "$DEMO\figures"

python -m scripts.predict models
python -m scripts.predict single --dataset ulb --version course-demo-logistic --input "$DEMO\single.json"
python -m scripts.predict batch --dataset ulb --version course-demo-logistic `
  --input "$DEMO\batch.csv" --output "$DEMO\decisions.csv"
"Thư mục demo: $DEMO"
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Ở cửa sổ PowerShell thứ hai, gán lại `$DEMO` bằng đường dẫn vừa in. PowerShell 5.1 gán `curl` thành alias của `Invoke-WebRequest`, nên dùng `Invoke-RestMethod` hoặc gọi thẳng `curl.exe`.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/models
Invoke-RestMethod -Method Post -ContentType "application/json" -InFile "$DEMO\request.json" http://127.0.0.1:8000/predict
```

Mở dashboard ở cửa sổ thứ ba:

```powershell
.\.venv\Scripts\Activate.ps1
$env:AI4LIFE_API_PORT = "8000"
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Dashboard tích hợp của nhóm, dùng lại `$DEMO`, `$CATALOG_SHA` và `$env:AI4LIFE_REGISTRY` ở trên:

```powershell
python -m scripts.evaluate --dataset ulb --catalog "$DEMO\catalog.json" `
  --catalog-sha256 $CATALOG_SHA --registry $env:AI4LIFE_REGISTRY `
  --version course-demo-logistic --dashboard-reports "$DEMO\dashboard-reports"
$env:AI4LIFE_REPORTS = "$DEMO\dashboard-reports"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```
