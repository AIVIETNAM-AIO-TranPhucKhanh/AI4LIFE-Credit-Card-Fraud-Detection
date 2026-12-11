# sparkov-cold · mlp

Giao dịch Sparkov không yêu cầu lịch sử khi serve, kể cả khi thẻ có trong train. Phiên bản `opt-r1-sparkov-cold-platt`, parent `dev01-sparkov-cold-mlp`.

Fit trên 85% đầu của train, transformers trong fit, Platt trên 7,5% kế tiếp, ngưỡng tại 7,5% cuối. Outer gồm 224,989 giao dịch, 1,249 fraud. AP raw 0.8591, ROC AUC 0.9973. Top 1% bắt 89.51% số fraud và 98.19% giá trị fraud. Điểm đưa qua endpoint là ước lượng xác suất hồi cứu. Ngưỡng cố định 0.7305009518. Decision dùng ≥.

Ngân sách được dùng để chọn ngưỡng trên tập policy selection. Các dòng dưới đây đếm kết quả áp dụng ngưỡng cố định trên development validation. Offline Top-K xếp hạng lại từng cohort và xét đúng K điểm cao nhất; số TP có thể khác ở cùng tỷ lệ danh nghĩa.

| policy budget | fp | tp | recall | amount_captured | hypothetical_cost |
|---|---|---|---|---|---|
| 0.0010 | 0 | 195 | 0.1561 | 48107.4200 | 623240.6600 |
| **0.0050 (frozen)** | 47 | 802 | 0.6421 | 463372.1800 | 211245.9000 |
| 0.0100 | 801 | 1080 | 0.8647 | 650344.5900 | 29433.4900 |
| 0.0200 | 3027 | 1194 | 0.9560 | 664498.2500 | 26979.8300 |
| 0.0500 | 9791 | 1232 | 0.9864 | 669853.5000 | 55634.5800 |

Chi phí mô phỏng gồm 5 đơn vị cho mỗi review và giá trị fraud còn sót. Ngân sách chỉ ràng buộc trên đoạn policy selection. AP thay đổi giữa các mùa. Cohort cold-profile gồm mọi giao dịch; chỉ 16 giao dịch trong outer thực sự là lần đầu xuất hiện của thẻ.

HTTP loopback P50/P95/P99 6.42/9.19/11.23 ms. Fit base 8.25 s, peak worker 815 MiB. Base artifact 51,324 bytes. Checksum bundle hiệu chỉnh `cc5dfcf0bd7d874712fb8e5c802c4a6f4d3d4ebeb410182394a470ceeeb22691`. Xem [aggregate validation đã lưu](r1-validation.json) và [quy trình dữ liệu](../DATASET_SOURCES.md).

Dùng để chạy nghiên cứu và kiểm tích hợp local. Quyền release, SLA và kết quả trên cohort độc lập đang chờ xác nhận.
