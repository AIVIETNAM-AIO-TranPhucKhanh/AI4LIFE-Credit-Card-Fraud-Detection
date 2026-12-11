# sparkov-history · xgboost

Có state đúng thẻ, đúng thứ tự hoặc replay lịch sử khả dụng trước target. Phiên bản `opt-r1-sparkov-history-platt`, parent `dev01-sparkov-history-xgboost`.

Fit trên 85% đầu của train, transformers trong fit, Platt trên 7,5% kế tiếp, ngưỡng tại 7,5% cuối. Outer gồm 224,989 giao dịch, 1,249 fraud. AP raw 0.9699, ROC AUC 0.9995. Top 1% bắt 97.84% số fraud và 99.73% giá trị fraud. Điểm đưa qua endpoint là ước lượng xác suất hồi cứu. Ngưỡng cố định 0.9678663463. Decision dùng ≥.

Ngân sách được dùng để chọn ngưỡng trên tập policy selection. Các dòng dưới đây đếm kết quả áp dụng ngưỡng cố định trên development validation. Offline Top-K xếp hạng lại từng cohort và xét đúng K điểm cao nhất; số TP có thể khác ở cùng tỷ lệ danh nghĩa.

| policy budget | fp | tp | recall | amount_captured | hypothetical_cost |
|---|---|---|---|---|---|
| 0.0010 | 0 | 189 | 0.1513 | 117786.7500 | 553531.3300 |
| **0.0050 (frozen)** | 2 | 894 | 0.7158 | 499242.0700 | 175611.0100 |
| 0.0100 | 643 | 1214 | 0.9720 | 664333.1000 | 15324.9800 |
| 0.0200 | 2720 | 1238 | 0.9912 | 669345.9600 | 20817.1200 |
| 0.0500 | 9044 | 1246 | 0.9976 | 670297.0200 | 51526.0600 |

Chi phí mô phỏng gồm 5 đơn vị cho mỗi review và giá trị fraud còn sót. Ngân sách chỉ ràng buộc trên đoạn policy selection. Thiếu state làm thay đổi hợp đồng. History ở thử nghiệm đã warm từ train; cần đo phục hồi state khi triển khai.

HTTP loopback P50/P95/P99 10.61/14.37/15.34 ms. Fit base 4.54 s, peak worker 1400 MiB. Base artifact 317,960 bytes. Checksum bundle hiệu chỉnh `c8310e187fdde64847e1654dbdd7a89fb331adde9c0cbd0d95fdedce6df70608`. Xem [aggregate validation đã lưu](r1-validation.json) và [quy trình dữ liệu](../DATASET_SOURCES.md).

Dùng để chạy nghiên cứu và kiểm tích hợp local. Quyền release, SLA và kết quả trên cohort độc lập đang chờ xác nhận.
