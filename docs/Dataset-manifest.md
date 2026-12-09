# Hợp đồng dữ liệu giao dịch và manifest

`scripts.split_datasets` ghi `manifest.json` phiên bản 3 cùng các tập `train`, `val` và `test`. Thư mục đầu ra dưới `data/processed/training/<dataset>/` phụ thuộc vào checksum nội dung các tệp nguồn. Cùng dữ liệu nguồn và cùng phiên bản quy tắc sẽ dùng lại cùng thư mục.

## Mã giao dịch, thực thể và thời gian

| Dataset | `transaction_id` | `entity_id` | Thời gian | Đơn vị tiền |
| --- | --- | --- | --- | --- |
| Sparkov | `trans_num` | `cc_num` | `event_time` giờ địa phương từ nguồn, `time_seconds` tính từ giao dịch đầu hai CSV | USD |
| ULB | Tiền tố SHA-256 của CSV gốc và vị trí dòng trước khi sắp xếp | — | Giữ `Time`, số giây từ giao dịch đầu của nguồn | EUR |
| IEEE-CIS | `TransactionID` | — | Giữ `TransactionDT`, số giây từ mốc tương đối do nguồn đặt | USD |
| S6E11 | `id` | — | `time_seconds` để trống. Giờ và thứ được giữ như đặc trưng rời rạc | USD |
| CardHistory-Fraud | `row_id` | `card` | `event_time` giờ địa phương từ nguồn, `time_seconds` tính từ 01/01/1970 00:00:00 trên cùng trục giờ địa phương | USD |

Đọc ID, mã danh mục và khóa lịch sử của projection chuẩn dạng chuỗi. Giữ số 0 ở đầu và token hợp lệ như `NA`. Ô rỗng được ghi là giá trị thiếu. Mỗi ID phân biệt trong phạm vi dataset. Khi gộp nguồn, dùng cặp dataset và ID làm khóa. ULB giữ các dòng nguồn giống nhau với ID khác nhau theo vị trí gốc. `entity_id` có thể để trống trong bản ghi thiếu mã. Các cột mã thẻ ẩn danh của IEEE-CIS là thuộc tính phân loại. Nguồn này thiếu khóa thực thể ổn định được công bố.

`amount` giữ đơn vị và dấu ở nguồn, bao gồm số âm khi hoàn tiền. Đơn vị theo [phân tích KAN-27](data-analysis.md) và [tài liệu CardHistory](https://huggingface.co/datasets/toloka/CardHistory-Fraud#columns). Múi giờ của các nguồn giờ địa phương chưa được cung cấp. `time.timezone` trong manifest để `null`.

## Chia tập

| Dataset | Quy tắc |
| --- | --- |
| Sparkov | Gộp hai CSV rồi sắp theo thời gian. Mốc validation lùi ba tháng lịch từ giao dịch cuối của `fraudTrain.csv`. Mốc test là thời điểm sớm nhất của `fraudTest.csv`. |
| ULB | Train trước giây 64.800. Validation từ giây 64.800 đến trước 86.400. Test từ giây 86.400 trở đi. Ngày 1 và ngày 2 là các cửa sổ 24 giờ theo đồng hồ tương đối. |
| IEEE-CIS | Sắp `train_transaction.csv` có nhãn theo `TransactionDT` rồi chia khoảng 70/15/15. Tệp test Kaggle phục vụ suy luận. |
| S6E11 | Sắp theo ID trước khi chia ngẫu nhiên có phân tầng 70/15/15 với seed 42. Dùng các dòng có nhãn trong `train.csv`. Tệp test Kaggle phục vụ suy luận. |
| CardHistory-Fraud | Giữ nhóm `train`, `validation`, `test` do nguồn cung cấp và thứ tự theo thẻ rồi thời gian. Train và validation có thể chồng thời gian. Test nằm sau cả hai. |

`split_strategy.method` nhận `chronological`, `stratified` hoặc `source`. Với chia theo thời gian, `cutoffs_seconds.val` và `cutoffs_seconds.test` là mốc đầu bao hàm. Các dòng cùng thời điểm nằm chung một tập. Các phương pháp còn lại có `cutoffs_seconds: null`. `first_time_seconds` và `last_time_seconds` trong từng tập là biên quan sát. S6E11 để trống hai biên này.

## Đầu vào mô hình

Chọn đúng `features.numeric` và `features.categorical` trong manifest. `features.shared` ghi bộ cột cho phép đối chiếu chung, hiện gồm `amount`. Chọn `is_fraud` làm nhãn. ID, cột thời gian chuẩn hóa và khóa phục vụ lịch sử đứng ngoài danh sách đầu vào trực tiếp.

- ULB giữ các thành phần PCA có trong nguồn. Sparkov thêm loại giao dịch và quy mô dân số nếu có. Khóa điểm bán được dùng khi xây dựng đặc trưng lịch sử.
- IEEE-CIS giữ tập cột số và cột mã được khai báo trong code. Bảng định danh vẫn truy cập được qua hàm đọc native khi cần phân tích riêng.
- S6E11 giữ các cột nghiệp vụ được khai báo trong code. Các cờ có nguy cơ lộ nhãn như `is_ai_generated_scam_attempt` và `merchant_risk_score` đứng ngoài danh sách.
- CardHistory-Fraud giữ kênh thanh toán, MCC và khu vực. `scenario`, `origin`, `episode`, `is_probe` và `errors` đứng ngoài schema đầu vào chuẩn.

Các cột tùy chọn vắng mặt được ghi vào `missing.absent_optional_columns`. Ô trống của cột tùy chọn được giữ là null. Mã giao dịch, số tiền, nhãn nhị phân và thời gian nguồn bắt buộc phải hợp lệ. S6E11 được khai báo là nguồn thiếu thời điểm đầy đủ.

Khi huấn luyện, fit bộ điền giá trị và bộ mã hóa chỉ trên train.

1. Điền số thiếu bằng trung vị của cột trên train. Dùng 0 cho cột hoàn toàn thiếu trên train.
2. Đọc danh mục dưới dạng chuỗi. Thay mục thiếu bằng danh mục dành riêng `__MISSING__`, rồi fit `OneHotEncoder(handle_unknown="ignore")` trên train.
3. Lưu thứ tự cột, danh sách danh mục, các giá trị điền và bộ mã hóa đã fit trong pipeline. Dùng lại cùng pipeline cho validation, test và suy luận. Danh mục mới được mã hóa thành các cột 0 trong nhóm tương ứng.

Đặc trưng lịch sử dùng `entity_id` và chỉ đọc giao dịch xảy ra trước thời điểm đang chấm. Các giao dịch đồng thời không cung cấp lịch sử cho nhau.

## Đọc tập và bảo vệ holdout

Manifest ghi URL nguồn, phiên bản theo nội dung, checksum từng tệp, đơn vị tiền, mốc thời gian, chính sách cột thiếu và thống kê số dòng cùng tỷ lệ gian lận. Mỗi tập có tên tệp, checksum và vai trò `development` hoặc `final_test`.

Data Owner dùng hai lệnh sau trong kho được cấp quyền. Ví dụ này chuẩn bị ULB. Nếu dữ liệu nguồn đã có sẵn dưới `$DATA_ROOT/raw/<dataset>`, chạy trực tiếp lệnh chia.

`prepare_datasets` bị khóa mặc định, vì dữ liệu gốc chứa cả phần sẽ thành tập test. Chỉ Data Owner bật khóa bằng `AI4LIFE_ENABLE_HISTORICAL_ACQUISITION=1`. Thiếu biến này, lệnh dừng với thông báo `Historical acquisition may access reserved splits`. Thành viên khác không tự tải mà dùng train/validation và manifest đã pin do Data Owner bàn giao.

Cài công cụ tải bằng `requirements/data.txt` (Kaggle CLI, Hugging Face Hub, PyArrow). Kaggle cần đăng nhập (`~/.kaggle/access_token` hoặc `kaggle.json`) và đã chấp nhận rules của competition IEEE-CIS và S6E11. Thư mục nguồn phải đúng tên dataset: `sparkov`, `ulb`, `ieee-cis`, `s6e11`, `cardhistory-fraud`.

```sh
python -m pip install --only-binary=:all: -r requirements/data.txt
AI4LIFE_ENABLE_HISTORICAL_ACQUISITION=1 python -m scripts.prepare_datasets ulb --download-only --data-dir "$DATA_ROOT"
python -m scripts.split_datasets ulb --data-dir "$DATA_ROOT"
```

Trên Windows (PowerShell), `$env:` giữ biến cho cả phiên, không chỉ cho một lệnh như bash. Mở khóa trong `try` và trả lại giá trị cũ trong `finally`, để khóa đóng lại kể cả khi lệnh tải lỗi:

```powershell
python -m pip install --only-binary=:all: -r requirements/data.txt
$previous = $env:AI4LIFE_ENABLE_HISTORICAL_ACQUISITION
try {
    $env:AI4LIFE_ENABLE_HISTORICAL_ACQUISITION = "1"
    python -m scripts.prepare_datasets ulb --download-only --data-dir $DATA_ROOT
} finally {
    $env:AI4LIFE_ENABLE_HISTORICAL_ACQUISITION = $previous
}
python -m scripts.split_datasets ulb --data-dir $DATA_ROOT
```

Bàn giao đúng hai tệp train và validation cùng manifest v3 đã được Data Owner pin. Gửi pin SHA-256 qua kênh tin cậy riêng. Dashboard kiểm tra pin, vai trò, checksum và biên thời gian khi người dùng mở tập. Tập test dành cho chấm offline bằng pipeline và ngưỡng đã khóa. Để tái tạo projection v3 cũ có mã đã bị chuyển kiểu, dùng dữ liệu nguồn trong thư mục làm việc mới rồi phát hành pin mới cho output. [Protocol catalog development trên PR #18](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/blob/b1adf709a2e41f9f159df84119becca51d64a917/docs/TEAM_DEVELOPMENT_PROTOCOL.md)
