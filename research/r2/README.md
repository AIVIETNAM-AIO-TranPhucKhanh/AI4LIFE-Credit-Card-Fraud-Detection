# AI4LIFE R2 · mã nghiên cứu và số liệu tổng hợp

R2 là nghiên cứu development đã thực hiện với các giao thức và ngữ cảnh cố định. Mở [bảng kết quả tổng hợp](aggregate-review.json), [hiệu ứng ghép cặp](figures/paired-effects.png) và [biên chính sách](figures/operating-frontier.png). AP là Average Precision. Các khoảng bootstrap nhạy với cohort và cách chọn block. Kết quả này thuộc development hồi cứu. Các lựa chọn R2 không dùng để công bố ngưỡng R1 mới.

| Luồng | Nguồn | Vai trò |
|---|---|---|
| Sparkov feature, model và threshold transfer | [Protocol](RESEARCH_PROTOCOLS/R2-SPARKOV-CHRONO-01.json) · [Chuẩn bị feature](EXPERIMENT_REGISTRY/prepare.py) · [Benchmark theo fold](EXPERIMENT_REGISTRY/benchmark.py) · [Frozen transfer](EXPERIMENT_REGISTRY/frozen_operating.py) · [Paired bootstrap](EXPERIMENT_REGISTRY/summarize.py) | Bốn tuần development. Sử dụng Sparkov official train. Tách train, calibration, policy và evaluation theo lịch. |
| Sparkov category stress và weak label | [Category protocol](RESEARCH_PROTOCOLS/R2-SPARKOV-CATEGORY-02.json) · [Runner](EXPERIMENT_REGISTRY/stress.py) · [Weak-label protocol](RESEARCH_PROTOCOLS/R2-SPARKOV-WEAK-03.json) · [Runner](EXPERIMENT_REGISTRY/weak.py) | Điều kiện corruption được mô phỏng. So sánh weak-label trên Sparkov development và ghi đủ các kết quả âm. |
| IEEE-CIS transaction-only | [Protocol](IEEE_PILOT/protocol.json) · [Runner](IEEE_PILOT/run.py) · [Paired day-block summary](IEEE_PILOT/summarize.py) | 24 fit của ba mô hình trên 4 fold và hai nhóm feature. Sử dụng phần đầu development của member transaction đã pin. Identity join chưa được thử. |
| R1 | `research/optimization/`, `config/optimization-r1.json` và `config/optimization-grid-r1.json` có sẵn trong RC2 | R1 dùng registry private và nhãn/cuộc thử nghiệm lịch sử theo quyền của custodian. Các lệnh `verification/` trong RC2 tách khỏi luồng R2. |

Gói này chứa mã R2 đã chuyển đường dẫn input/output sang cấu hình cục bộ. Source freeze và các checkpoint gốc là nguồn phục vụ tái lập bitwise. Bản copy có định danh khác vì được chuyển bố cục và chạy Ruff để phù hợp CI của repo. Dùng thư mục đầu ra mới cho từng phép tái lập. Bản clean course chạy [notebook synthetic](../../notebooks/01-synthetic-core.ipynb) từ RC2. Notebook course tự tạo dữ liệu mẫu và phù hợp với người chưa có quyền dữ liệu nghiên cứu.

## Điều kiện môi trường nghiên cứu

Dùng Python 3.11 và research lock thích hợp của repo. Môi trường macOS đã kiểm import với NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, CatBoost 1.2.10, XGBoost 3.2.0, PyArrow 26.0.1, Torch 2.9.1 và threadpoolctl 3.8.0. Dùng [dependency README](../../requirements/README.md) để chọn môi trường. Runtime API/CLI/dashboard cài theo lock riêng. Exact digest Sparkov Cold trên Linux đã không khớp trong nghiệm thu R1, nên chỉ dùng cấu hình tương thích đã xác nhận cho replay exact.

## Tái lập có quyền

Chỉ vận hành các runner khi được cấp quyền với đúng dữ liệu, archive và workspace private. Cờ môi trường biểu thị người chạy đã kiểm tra quyền. Từ root của checkout có add-on, thiết lập các biến sau rồi khởi tạo thư mục private mới nằm ngoài Git:

- `AI4LIFE_R2_AUTHORIZED=1`
- `AI4LIFE_R2_WORKDIR` là đường dẫn thư mục private mới.
- `AI4LIFE_R2_FROZEN_PACKAGE` là root đã xác minh của bản phục hồi R1. Tại đó có manifest `FROZEN_CANDIDATES.json` và `payload/repo`, bao gồm registry và các manifest lịch sử.
- `AI4LIFE_R2_SPARKOV_TRAIN` trỏ đến đúng official train với SHA-256 trong protocol. Cấp path qua Data Owner.
- `AI4LIFE_R2_IEEE_ARCHIVE` trỏ đến archive IEEE-CIS có quyền và đã pin. Dùng riêng code Core đã xác minh ở commit `6a91a1e3ee757fba74cc59a075200a91dd9f00b5` làm `AI4LIFE_R2_IEEE_CODE` cho pilot transaction-only.

`python research/r2/initialize_workspace.py "$AI4LIFE_R2_WORKDIR"` tạo các binding cho **bản copy** của protocol. Workspace cũ được báo lỗi khi tồn tại. Lệnh khởi tạo chỉ copy configs. Đối với người có quyền tái lập, thứ tự dependency Sparkov là `prepare.py → frozen_operating.py → benchmark.py → summarize.py`, sau đó `stress.py`, `weak.py`, `verify_research.py`. IEEE chạy độc lập bằng `IEEE_PILOT/run.py → IEEE_PILOT/summarize.py`. Gọi các file theo các đường dẫn trong bảng. Giữ output parquet, .npz, .pt và các báo cáo trial chi tiết trong workspace private. Dùng [bảng tổng hợp đã chọn](aggregate-review.json) để đọc kết quả offline.

Bản bổ sung đã qua compile, Ruff, format, xác minh chốt quyền và workspace, import môi trường research, binding SHA của protocol, và kiểm AP/ROC/policy trên bốn điểm synthetic. Các lệnh huấn luyện với dữ liệu thật cần chạy theo quyền và thực hiện trong kỳ có nghiên cứu tái lập được duyệt.
