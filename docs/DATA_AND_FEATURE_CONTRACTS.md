# Data và native feature contracts

| Profile | Input / predictor | State |
|---|---|---|
| ULB | `Time`, `V1..V28`, `Amount`; optional `transaction_id`; 29 predictors, Time dùng clock | Independent/replay theo event time. Amount hữu hạn không âm. Label development `Class`. |
| Sparkov Cold | `trans_num, trans_date_trans_time, cc_num, merchant, category, amt`; 7 predictors | Chỉ transaction hiện tại. Giữ ID/card dưới dạng token chính xác. Label development `is_fraud`. |
| Sparkov History | Cùng native raw, 19 predictors với 12 rolling/merchant history features | Cùng thẻ, state strictly earlier clock, equal-clock events không thấy nhau. Nondecreasing replay, reject duplicate ID. |
| IEEE-CIS | TransactionID/DT/Amt, ProductCD, card/address/email codes, C/D/M. 62 predictors đúng thứ tự metadata | Numeric nullable measures có missing flags; ProductCD bắt buộc. Transaction-only. Label development `isFraud`. |

Xem `GET /models` và [Inference Contract](INFERENCE_CONTRACT.md) để lấy danh sách trường và yêu cầu lịch sử. Tài liệu [manifest v3](Dataset-manifest.md) mô tả schema và thời gian của dữ liệu nhóm. Unseen category hợp lệ theo schema được adapter tiếp nhận khi phù hợp; đây là quy tắc xử lý input chứ không cam kết calibration khi drift.

## Development catalog

Đặt manifest cạnh đúng hai CSV `train.csv` và `validation.csv` (hoặc `val.csv`). Dùng [schema](../config/development-catalog.schema.json). Custodian xuất file development tách rời raw container, ghi tên/hash/row count và khoảng clock `train < validation_start`, `validation_start ≤ event_clock < development_end`. Hash manifest đến từ kênh tin cậy, độc lập với file đi kèm. `source_sha256` là upstream identity đã attest để so với training metadata. Với Sparkov dùng timestamp giây kiểu `YYYY-MM-DD HH:MM:SS`, với ULB/IEEE dùng clock native. Catalog không cho đường dẫn nested, symlink hoặc hardlink; chỉ đọc hai tên đã pin trong thư mục manifest. Trước khi đọc nhãn, xác minh file và đọc clock, check boundaries, số hàng, order. Sau đó check IDs, labels và ULB overlap policy. Runtime yêu cầu storage đã phân quyền và manifest do custodian ký/pin; SHA tự khai trong cùng folder chưa cung cấp thẩm quyền.

Đường `load_development` lịch sử vẫn hiện diện để tái lập. Nó chỉ sử dụng data fingerprints đã allowlist, nhưng ULB/IEEE legacy có quét metadata clock từ container chung. Giao diện `--catalog` dùng file đã tách. Không dùng legacy acquisition trong workflow tích hợp hoặc mở holdout. Các chức năng train/test split cũ được tham chiếu ở archive lịch sử.
