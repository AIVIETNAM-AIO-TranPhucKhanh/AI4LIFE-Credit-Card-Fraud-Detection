# ulb · random_forest

Giao dịch PCA ẩn danh, không có thẻ; ưu tiên shortlist và kiểm soát số review. Phiên bản `opt-r1-ulb-platt`, parent `rf-stable01-ulb-random_forest`.

Fit trên 85% đầu của train, transformers trong fit, Platt trên 7,5% kế tiếp, ngưỡng tại 7,5% cuối. Outer gồm 56,402 giao dịch, 57 fraud. AP raw 0.7643, ROC AUC 0.9442. Top 1% bắt 82.46% số fraud và 69.37% giá trị fraud. Điểm đưa qua endpoint là ước lượng xác suất hồi cứu. Ngưỡng cố định 0.02631134538. Decision dùng ≥.

Ngân sách được dùng để chọn ngưỡng trên tập policy selection. Các dòng dưới đây đếm kết quả áp dụng ngưỡng cố định trên development validation. Offline Top-K xếp hạng lại từng cohort và xét đúng K điểm cao nhất; số TP có thể khác ở cùng tỷ lệ danh nghĩa.

| policy budget | fp | tp | recall | amount_captured | hypothetical_cost |
|---|---|---|---|---|---|
| 0.0010 | 6 | 43 | 0.7544 | 7432.4100 | 5043.6800 |
| **0.0050 (frozen)** | 382 | 47 | 0.8246 | 8484.1900 | 5891.9000 |
| 0.0100 | 689 | 47 | 0.8246 | 8484.1900 | 7426.9000 |
| 0.0200 | 1274 | 49 | 0.8596 | 9685.7100 | 9160.3800 |
| 0.0500 | 2920 | 50 | 0.8772 | 9685.7100 | 17395.3800 |

Chi phí mô phỏng gồm 5 đơn vị cho mỗi review và giá trị fraud còn sót. Ngân sách chỉ ràng buộc trên đoạn policy selection. Outer có 57 fraud. Tỷ lệ alert vượt 0,5% và RF thua CatBoost frozen về AP.

HTTP loopback P50/P95/P99 8.83/11.42/12.55 ms. Fit base 3.01 s, peak worker 519 MiB. Base artifact 322,456 bytes. Checksum bundle hiệu chỉnh `50d9709763d14d9ca348e376a65802ff5d20051157cf267246da1588b7cb7561`. Xem [aggregate validation đã lưu](r1-validation.json) và [quy trình dữ liệu](../DATASET_SOURCES.md).

Dùng để chạy nghiên cứu và kiểm tích hợp local. Quyền release, SLA và kết quả trên cohort độc lập đang chờ xác nhận.
