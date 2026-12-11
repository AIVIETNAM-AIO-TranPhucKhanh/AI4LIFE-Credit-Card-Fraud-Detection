# Experiment Handbook · Sổ tái tạo và diễn giải kết quả

> Tài liệu lưu lại kết quả và trạng thái tại thời điểm nghiên cứu. Một số dẫn chiếu đến bằng chứng nội bộ được lược bỏ. Xem trạng thái phát hành và các gói tải tại [Full Research Release](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1).

Mỗi phép so sánh cần bốn định danh: phiên bản model, cohort, role dùng để chọn tham số và metric. Ledger lịch sử có 17 bundle v0.1.1, 32 model tabular của research baseline và 4 ứng viên locked-Platt. Các định danh này có quan hệ parent/child; đếm chúng như những bộ dữ liệu độc lập sẽ làm phồng evidence.  · [Model cards](../model-cards)

## Chặng 1 · Từ KAN-4 tới R1

1. **Chốt câu hỏi.** KAN-4 thiết lập ULB temporal split và các baseline, Core v0.1.1 mở rộng Sparkov Cold/History và IEEE-CIS. Giữ ID giao dịch và cohort sạch trùng, lưu ngưỡng và phân loại riêng theo track. Muốn kiểm tra một phát biểu, tìm row ứng với cả bốn khóa ở bảng VERIFIED_METRICS.
2. **Benchmark tabular.** Dummy đo prevalence. Logistic làm đối chứng tuyến tính; Random Forest, XGBoost, LightGBM và CatBoost thử các dạng tương tác khác nhau. MLP, Isolation Forest, Autoencoder bổ sung đối chứng biểu diễn và anomaly. Trình tự fit/tune rồi dùng 85% trước calibrator làm thay đổi quy mô train so với đường v0.1.1 full-train. Đọc đúng track trước khi so AP, kể cả IEEE historical 0,5821.
3. **HPO.** 136 forward fits từ 4 profile × 2 origin × (8 họ × 2 cấu hình + 1 Dummy). Mỗi origin có cap 80.000 fit rows; objective 0,7 AP + 0,3 Recall@0,5%. Có 7/32 lựa chọn khác với grid trước. 126 ablation gồm 56 IF, 40 AE, 24 LightGBM ULB, 6 MLP Cold. Ghi âm cả saturation, warning hội tụ và giả thuyết không cải thiện. Eight adequate, 25 partial, 1 insufficient và 6 N/A là mức độ phủ cho 40 tổ hợp, không phải 40 model release.
4. **Các kết quả khó.** LightGBM ULB cải thiện mạnh sau sửa/fit biến thể thích hợp; điều này làm rõ giới hạn của ranking đầu tiên. AE/IF genuine-only dùng nhãn thật để lọc. Hybrid CDF có thể cải thiện ULB MLP+AE nhưng không nhất quán ở profile khác. GRU với context 8 khác rõ khi bỏ history; masked LSTM chỉ có một cấu hình nên không đủ xếp hạng cả họ. Cold MLP đặc biệt nhạy với category corruption. Các ca first-history đã quan sát không đủ genuine để ước lượng FPR của nhóm.
5. **Khóa model.** Calibrator fit trong một kỳ riêng, chọn threshold ở kỳ sau, giữ bits và operator. Owner chấp thuận Development Research Freeze ngày 06/12. Archive có hash bắt đầu 0928b85c, 1.914 checksum theo restore lịch sử. Outer đã được sử dụng trong nghiên cứu nên các kết quả thuộc retrospective development.

[Index đủ 262 trial, mỗi dòng có profile, cohort và option](trial-index.csv) · [11 notebook](../../notebooks/research/README.md)

## Chặng 2 · Bốn câu hỏi mới trên Sparkov

| ID | Train, đối chứng và budget | Đầu ra, giới hạn và quyết định |
|---|---|---|
| R2-SPARKOV-CHRONO-01 | Official train SHA fd713920…a3e75d. Gọi ngày đầu evaluation là s. Fit [s−146,s−42), calibration [s−35,s−21), policy [s−14,s−7), evaluate [s,s+7). Thêm gap giữa inner fit và tune. Bốn s bắt đầu từ 24/05/2020, seed 23127, 2 threads. | Tạo 4 × 10 cấu hình gồm Dummy, Logistic và LightGBM theo ba nhóm feature. Khóa ID, labels, timestamps, amounts. Chênh AP chính +0,09901 cho behavioral so temporal ở LightGBM cố định. Khoảng có điều kiện một ngày [0,05907; 0,13475]; hai ngày [0,06239; 0,13167]. Giữ history, không thay R1. |
| R2-002-FROZEN-TRANSFER | Cùng nguồn trên, replay hai bundle R1 theo hash/version/thresh. 68.946 dòng chọn policy, 15.687 embargo, 140.356 evaluation; policy fit lại được gắn tên nghiên cứu riêng. | R1 Cold + History khớp bitwise 224.989 điểm mỗi profile. Nominal FPR 0,1% giúp thêm 117 TP Cold, đổi lại thêm 107 FP; History thêm 205 TP và 145 FP. Bảng còn mức 1% và 5%. Không chọn policy có threshold mới để đưa vào Registry. |
| R2-SPARKOV-CATEGORY-02 | Cùng 4 tuần. So mô hình có/không có dropout khi huấn luyện trên clean và ba perturbation, gồm mất category 36 giờ. | ΔAP +0,01147 khi outage, khoảng hai ngày cắt 0; clean ΔAP âm. Đây là stress giả lập áp lên giao dịch benchmark, không phải quan sát outage thật. Dừng trước tích hợp. |
| R2-SPARKOV-WEAK-03 | Tuần cuối, 1%/10% fraud train được tiết lộ, seed mask 907/1907/2907. IF hoàn toàn unlabeled, deviation-loss MLP và LightGBM dùng cùng mask; policy dùng quantile trên pool unlabeled. | 12 hoặc 123 fraud được lộ; 19.935 giao dịch, 177 fraud. MLP thua cây 6/6; IF AP 0,22562. Negative result thuộc hai mức nhãn, một tuần và cấu hình đã chạy. |

Feature groups là bốn biến native (amount, log amount, category, online), thêm hour/day-of-week/is-night rồi thêm history strictly prior. Logistic fit preprocessing trên train, tree cố định 90 estimator, learning rate 0,08, min_child_samples 50; baseline leaf=15. Inner tune thử leaf 31 ở cùng ngân sách và refit trên role train. Không làm lại fit khi cấu hình được chọn đã bằng 15. Chi phí bốn fold chính khoảng 23,1 giây; peak RSS tiến trình khoảng 1,37 GiB. Bảy ngày maturity gắn vào thiết kế vì nguồn thiếu timestamp xác nhận fraud. [Protocol](../../research/r2/RESEARCH_PROTOCOLS/R2-SPARKOV-CHRONO-01.json) · [Kết quả và ngân sách](../../research/r2/aggregate-review.json)
## Chặng 3 · IEEE-CIS transaction-only

R2-IEEE-TXN-DERIVED-01 chạy trên prefix development lịch sử của train_transaction đã pin. Bốn tuần evaluation bắt đầu ở ngày event-clock 121, 128, 135 và 142. Lấy 45.000 giao dịch fit gần nhất trước s−42 ngày, mở rộng nếu cần giữ tie; fit calibrator [s−35,s−28), policy [s−21,s−14). Mỗi role cần ít nhất 10 fraud và 10 genuine. Nhóm 70 biến thêm tám biến theo email, missingness, phần lẻ amount vào 62 native; không join bảng khác. [Protocol IEEE](../../research/r2/IEEE_PILOT/protocol.json)

| Estimator | Cấu hình giữ cố định trong mỗi cặp | Mean AP 62 → 70 | ΔAP và khoảng 95% theo ngày |
|---|---|---:|---|
| CatBoost | 100 cây, depth 6, lr 0,1, category native | 0,41626 → 0,42173 | +0,00547 [−0,00082; 0,01280] |
| XGBoost | 100 cây, depth 5, histogram, lr 0,1; train-only OHE | 0,41971 → 0,42029 | +0,00058 [−0,00475; 0,00448] |
| MLP | hidden 32, alpha 0,001, 15 epochs, batch 256, scaled/OHE | 0,36178 → 0,36172 | −0,00006 [−0,00791; 0,00760] |

Cùng seed 841, định danh fit/calibration/policy/evaluation và thời lượng được ghi ở mỗi JSON. Cả 24 fit đã hoàn tất. MLP dùng giới hạn epoch; warning hội tụ ghi ở từng trial. Bootstrap 400 draws cùng day weights cho 62 và 70 biến trong từng fold. Mức tăng CatBoost có recall và FPR theo hướng thuận lợi, nhưng không đạt effect size đăng ký và cận dưới dương. Đối chứng R1 CatBoost dùng thiết kế, fit size và số cây khác, nên sử dụng thí nghiệm này để quyết định **có tiếp tục mở rộng feature**; không quy chênh lệch giữa mean fold AP R2 và AP R1 cho kiến trúc.
## Chặng 4 · Phép thử bị dừng và điều kiện mở lại

- ULB thiếu độ dài cho bốn tuần; dùng bằng chứng sẵn có ở năm budget R1 để đo workload và số fraud tăng thêm. Ở budget 1% so 0,5%, TP cùng bằng 47 nhưng FP tăng từ 382 lên 689. Thiết kế team short-window chỉ có thể mở lại với nguồn/pin team và class support thực.
- CardHistory cần shard provenance, quyền, entity và clock; tránh episode/probe markers làm lộ nhãn. S6E11 cần stratified protocol riêng khi không có reliable timestamp. BAF cần cấp quyền và thiết kế theo nhóm có support. Không dùng BAF như sáu bank độc lập.
- Hướng CSNN, XBNet, DIF và AutoKeras giữ ở trạng thái defer. Chưa thu được benefit so với baseline cùng objective để biện minh compute và complexity tiếp theo. Bảng identity IEEE cần hợp đồng upstream và chứng cứ availability.

## Tái tạo và tiếp tục sau gián đoạn

Dùng môi trường Python 3.11 và đúng phiên bản phụ thuộc trong hướng dẫn phát hành. Đối chiếu protocol, danh mục trial đã công bố và checksum trước khi tái kiểm. Các phép thử R2 cần đúng nguồn development đã cấp quyền.

Khi cần chạy lại vì output hỏng, làm ở bản sao nghiên cứu riêng với cùng cấu trúc, prefix quyền hạn và nguồn đã pin. Sparkov dùng thứ tự prepare.py → frozen_operating.py → benchmark.py → summarize.py; stress.py và weak.py có protocol, checkpoint và điều kiện riêng. Mở R2-000, R2-001 và R2-002 trước khi quyết định có cần chạy bước tương ứng. Một stage hoàn tất phải khớp digest của file nó ghi. Đặt hai threads khi chạy native BLAS. Đối với neural pilot, checkpoint chứa model/optimizer, step, RNG và token liên kết preprocessing, mask, code. Lịch learning rate và early stopping không dùng trong fixed 200-step pilot. IEEE dùng mỗi trial làm đơn vị hoàn tất; nếu chết giữa fit, giữ flag partial, chỉ khởi động lại trial thiếu JSON hợp lệ. [Runner Sparkov](../../research/r2/EXPERIMENT_REGISTRY/benchmark.py) · [Runner IEEE](../../research/r2/IEEE_PILOT/run.py)
**Phân biệt nguồn.** R1 số liệu lịch sử theo archive; R2 là các fit mới; suite CI dùng synthetic fixtures; Sparkov là benchmark mô phỏng đã phát hành; operating-frontier là phép tính mới trên aggregate lịch sử. Các checkpoint được duyệt có trong gói artifact nghiên cứu của release. Score ở cấp giao dịch và dữ liệu nguồn chịu hạn chế được quản lý theo quyền của từng bộ dữ liệu.
