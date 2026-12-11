# ieee-cis · catboost

Transaction-only, schema 62 feature; cần giám sát missing indicator và categorical drift. Phiên bản `opt-r1-ieee-cis-platt`, parent `dev01-ieee-cis-catboost`.

Fit trên 85% đầu của train, transformers trong fit, Platt trên 7,5% kế tiếp, ngưỡng tại 7,5% cuối. Outer gồm 88,581 giao dịch, 3,042 fraud. AP raw 0.5260, ROC AUC 0.9136. Top 1% bắt 25.12% số fraud và 17.92% giá trị fraud. Điểm đưa qua endpoint là ước lượng xác suất hồi cứu. Ngưỡng cố định 0.9615321078. Decision dùng ≥.

Ngân sách được dùng để chọn ngưỡng trên tập policy selection. Các dòng dưới đây đếm kết quả áp dụng ngưỡng cố định trên development validation. Offline Top-K xếp hạng lại từng cohort và xét đúng K điểm cao nhất; số TP có thể khác ở cùng tỷ lệ danh nghĩa.

| policy budget | fp | tp | recall | amount_captured | hypothetical_cost |
|---|---|---|---|---|---|
| 0.0010 | 3 | 49 | 0.0161 | 6708.7390 | 490458.8490 |
| **0.0050 (frozen)** | 17 | 240 | 0.0789 | 34289.5660 | 463903.0220 |
| 0.0100 | 44 | 506 | 0.1663 | 56006.1800 | 443651.4080 |
| 0.0200 | 220 | 915 | 0.3008 | 106688.7610 | 395893.8270 |
| 0.0500 | 1517 | 1544 | 0.5076 | 203767.8020 | 308444.7860 |

Chi phí mô phỏng gồm 5 đơn vị cho mỗi review và giá trị fraud còn sót. Ngân sách chỉ ràng buộc trên đoạn policy selection. Ngưỡng này bỏ sót phần lớn fraud. CatBoost frozen có AP cao hơn, cần cohort mới để phân xử.

HTTP loopback P50/P95/P99 11.69/15.51/19.02 ms. Fit base 88.91 s, peak worker 1736 MiB. Base artifact 24,926,484 bytes. Checksum bundle hiệu chỉnh `2e2385d8ec2b8b0e7ab258e49129bfe5f837ff6f7f1787e63db1bc6addc61bea`. Xem [aggregate validation đã lưu](r1-validation.json) và [quy trình dữ liệu](../DATASET_SOURCES.md).

Dùng để chạy nghiên cứu và kiểm tích hợp local. Quyền release, SLA và kết quả trên cohort độc lập đang chờ xác nhận.
