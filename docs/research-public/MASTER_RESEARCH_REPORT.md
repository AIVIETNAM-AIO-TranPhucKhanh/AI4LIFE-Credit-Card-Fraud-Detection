# AI4LIFE · Phát hiện gian lận giao dịch dưới giới hạn điều tra

> Tài liệu lưu lại kết quả và trạng thái tại thời điểm nghiên cứu. Một số dẫn chiếu đến bằng chứng nội bộ được lược bỏ. Xem trạng thái phát hành và các gói tải tại [Full Research Release](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1).

**Báo cáo nghiên cứu cho hội đồng và nhóm phát triển · 08/12/2026**

## Tóm tắt

AI4LIFE xếp hạng rủi ro và chuyển các giao dịch vượt ngưỡng sang hàng đợi kiểm tra thủ công. Trên bốn tuần development Sparkov, thêm lịch sử thẻ vào LightGBM cố định tăng AP trung bình 0,0990 với khoảng bootstrap 95% có điều kiện [0,0624; 0,1317]. Tuy nhiên, cấu hình R2 tốt nhất chỉ đạt 0,9384 trên cùng các giao dịch mà XGBoost History R1 đạt 0,9666. Trên bốn tuần IEEE-CIS, tám đặc trưng dẫn xuất từ hợp đồng hiện có tăng AP của CatBoost 0,00547, thấp hơn mức tối thiểu 0,01 đã đăng ký. Nghiên cứu giữ bốn ứng viên R1. Code Core đã qua kiểm thử tích hợp cục bộ; vận hành phải giải quyết riêng ngân sách điều tra, nghiệm thu Linux và phê duyệt của nhóm. [R2 Sparkov](../../research/r2/aggregate-review.json)
## 1. Câu hỏi và tiêu chí quyết định

1. Với cùng transaction, fold và model, thông tin trước giao dịch có cải thiện xếp hạng hơn đặc trưng hiện thời và lịch không?
2. Hai cấu hình số lá và feature mở rộng có tạo lợi ích đủ để gánh chi phí training, inference và duy trì schema mới?
3. Một ngưỡng chọn từ kỳ trước chuyển sang kỳ sau với bao nhiêu true positive, false positive và khối lượng review?
4. Khi một phần nhãn fraud bị ẩn hoặc category bị gián đoạn, kết luận có giữ được qua nhiều cách lấy mẫu?
5. CLI, API, dashboard và replay có giữ đúng version, feature order và quyết định của model đã chọn?

R1 là development freeze được Owner chấp thuận. R2 dùng hypothesis, id và output mới. Thiết kế Sparkov yêu cầu mức tăng AP ít nhất 0,01 so với comparator phù hợp mạnh nhất cùng các điều kiện về recall và fraud amount. Thiết kế IEEE đặt CatBoost làm phép thử chính; yêu cầu tăng AP ít nhất 0,01, cận dưới dương, ít nhất ba fold cải thiện và đạt điều kiện FPR/recall. Các chỉ tiêu này phục vụ lựa chọn nghiên cứu. Chi phí nghiệp vụ và quyền triển khai thuộc các quyết định khác. [Protocol Sparkov](../../research/r2/RESEARCH_PROTOCOLS/R2-SPARKOV-CHRONO-01.json) · [Protocol IEEE](../../research/r2/IEEE_PILOT/protocol.json)

## 2. Nguồn dữ liệu và thông tin tại thời điểm chấm điểm

| Profile R1 | Học → outer development | Fraud trên outer | Thông tin và giới hạn |
|---|---:|---:|---|
| ULB | 170.882 → 56.402 | 57 | Amount và 28 PCA; Time xác định thứ tự. Loại 561 hàng outer trùng predictors với train theo protocol, giữ repeats hợp lệ trong cửa sổ. Không có định danh thẻ. |
| Sparkov Cold | 1.071.686 → 224.989 | 1.249 | Dữ liệu giao dịch từ bộ mô phỏng công bố. Model cold chỉ dùng sự kiện hiện tại và lịch. |
| Sparkov History | Cùng cohort với Cold | Cùng 1.249 | Dùng prefix cùng thẻ, chưa kể sự kiện ở đúng timestamp của target. Hai profile chia sẻ giao dịch. |
| IEEE-CIS | 413.378 → 88.581 | 3.042 | 62 predictor từ bảng transaction. ID và clock dùng để kiểm soát danh tính, thứ tự. Thời điểm upstream tạo từng biến ẩn danh còn hạn chế. |

R2 Sparkov dùng official fraudTrain có pin độc lập, huấn luyện và đánh giá trên dữ liệu của benchmark phát hành. R2 IEEE chỉ materialize số dòng development đã ghi trong manifest từ member train_transaction, đối chiếu hash archive, clock, ID, fraud counts và thời điểm bắt đầu validation; parser chỉ nhận phần prefix. Hai nguồn có clock, nhưng không có timestamp xác nhận nhãn. Các khoảng cách bảy ngày là giả định mô phỏng. Bảng identity, dữ liệu CardHistory, BAF và manifest team v3 thật cần đủ custody, pin và feature availability trước khi dùng.  · [Reader R2](../../research/r2/IEEE_PILOT/run.py)

## 3. Đối chiếu văn liệu và phương pháp

Yapp và Yeh so sánh chín họ, mười một cấu hình và chín tập/bộ biến thể. ULB và IEEE-CIS liên quan trực tiếp tới card fraud; German Credit đo credit risk; sáu bộ BAF xuất phát từ một họ dữ liệu account-opening. Lợi ích quan trọng với AI4LIFE là so mô hình tại điểm vận hành có cùng giới hạn FPR. Hình 3 gợi ý trade-off giữa recall và parity theo tuổi; vài điểm so sánh có recall cao hơn CSNN nhưng FPR ratio kém hơn. Không có công bố công bằng theo tuổi cho các cohort AI4LIFE. [Yapp & Yeh](https://doi.org/10.1016/j.frl.2025.109190)
Trong Nemenyi, K là số phương pháp được xếp hạng và N là số block độc lập. Với N=9, CD 5% xấp xỉ 5,0323 nếu K=11 và 4,0043 nếu K=9. Sáu hàng win–loss trong Table 8 tương thích với K=11 sau khi xét làm tròn của Figure 2. Phần mô tả hằng số lại dùng chín họ. Raw ranks, mã huấn luyện và S1–S3 chưa kiểm được. AI4LIFE vì thế tập trung vào hiệu ứng ghép theo giao dịch và block thời gian; số nguồn độc lập hiện chưa hỗ trợ xếp hạng phổ quát. [Tái tính](literature/rank_sensitivity.json) · [Demšar](https://www.jmlr.org/papers/v7/demsar06a.html)

Dal Pozzolo và cộng sự giải thích tác động của verification delay và feedback; R2 tách role và báo rõ simulated maturity. Từ DevNet, ta xây dựng pilot giữ cùng số nhãn tiết lộ và cùng unlabeled pool cho hai estimator. Họ BAF của Jesus và cộng sự định hướng đo disparity theo operating point và subgroup có support; dữ liệu hiện có chưa cho phép kết luận đó. [Nghiên cứu delay](https://dalpozz.github.io/static/pdf/TNNLS_2017.pdf) · [DevNet](https://arxiv.org/abs/1911.08623) · [Sổ nguồn gồm BAF, DIF, CSNN và Practical Handbook](literature/SOURCES.json)

## 4. Fit, calibration, policy và ước lượng

R1 chọn cấu hình trong phần sớm, refit trước 85% của historical training, fit calibrator trên phần 85–92,5% và chọn ngưỡng ở phần sau tới 100%. So với lịch sử có fit trên toàn train, số mẫu huấn luyện và bài toán quyết định khác nhau. Outer đã từng được xem trong quá trình nghiên cứu. R2 Sparkov có bốn tuần từ 24/05/2020, tách fit, inner tuning, calibration, policy và evaluation theo thời gian. LightGBM so 15/31 lá trong inner tune, chọn 31 chỉ khi tăng AP quá 0,002. IEEE so 62 với 70 biến trên đúng fit/calibration/policy/evaluation của từng fold; mỗi nhóm sử dụng cùng cấu hình và seed cho từng họ model. [Nguồn R1](../../config/optimization-r1.json) · [Experiment Handbook](EXPERIMENT_HANDBOOK.md)

AP bằng tổng precision tại mỗi mốc score nhân phần tăng recall ở mốc đó, gộp toàn bộ giao dịch đồng điểm. Trapezoidal PR-AUC nội suy hình thang giữa hai mốc, có thể cho giá trị khác. Platt ước lượng xác suất bằng sigmoid trên logit score; R1 giữ đúng hệ số và ngưỡng trong bundle. Để thử nominal FPR, R2 chọn ngưỡng trên negatives của kỳ policy, sau đó tính TP/FP trên kỳ evaluation kế tiếp. Oracle recall trên đường ROC của chính kỳ evaluation được ghi tách biệt. Top-K sắp score giảm dần, phá tie theo ID và dùng phần nguyên của tỷ lệ nhân số giao dịch. [Evaluator](../../research/r2/EXPERIMENT_REGISTRY/metrics.py) · [Hướng dẫn thuật toán](technical/TECHNICAL_HANDBOOK.md)

## 5. Kết quả R1 và chi phí vận hành

| Profile | Model + Platt | AP | Fraud phát hiện / tổng fraud | FP | Ngưỡng inclusive |
|---|---|---:|---:|---:|---:|
| ULB | Random Forest | 0,764283 | 47 / 57 | 382 | 0,026311345376405684 |
| Sparkov Cold | MLP | 0,859067 | 802 / 1.249 | 47 | 0,7305009517808382 |
| Sparkov History | XGBoost | 0,969875 | 894 / 1.249 | 2 | 0,9678663462806266 |
| IEEE-CIS | CatBoost | 0,526028 | 240 / 3.042 | 17 | 0,961532107813475 |

Với ULB, ngưỡng gắn budget 0,5% tạo 429 cảnh báo trong khi floor(0,005 × 56.402) = 282. Đưa budget lựa chọn xuống 0,1% trong chính thí nghiệm R1 lịch sử tạo 49 cảnh báo, phát hiện 43/57. Đi từ 49 lên 429 cảnh báo có thêm 4 TP và 376 FP. Trên IEEE, policy 0,5% chỉ gửi 257 giao dịch so với capacity danh nghĩa 442. Cấu hình 1% trong bảng cũ tạo 550 cảnh báo, trong đó 506 TP và 44 FP. Số liệu đủ để đặt câu hỏi về capacity và tổn thất bỏ sót; chọn lại ngưỡng qua outer này sẽ cần protocol xác nhận mới. [Năm policy mỗi profile](../model-cards/r1-validation.json)
![Số fraud phát hiện và cảnh báo nhầm của năm policy R1 trên outer](../../research/r2/figures/operating-frontier.png)

## 6. Kết quả R2 và quyết định

| Phép thử | Evidence trên development | Quyết định |
|---|---|---|
| Sparkov history, cùng LightGBM 15 lá | 79.593 giao dịch, 463 fraud. AP 0,81760 → 0,91661; tăng ở cả 4 tuần. CI 95% theo block hai ngày [0,06239; 0,13167]. | Giữ history khi hạ tầng có prefix đúng. Model R2 tốt nhất ở 31/15 lá lựa chọn theo inner đạt trung bình 0,93838; R1 History đạt 0,96661 trên đúng ID. |
| Sparkov tuning ở nhóm temporal | ΔAP −0,00554; CI [−0,01727; 0,01260]. | Dừng mở rộng tìm kiếm cho giả thuyết hai cấu hình này. |
| Chuyển threshold Sparkov | Trên 140.356 giao dịch sau embargo, Cold chuyển từ 575 TP/26 FP sang 692 TP/133 FP; History từ 648/1 lên 853/146 khi chọn nominal FPR 0,1% ở kỳ trước. | Được thêm recall với nhiều FP hơn. Giữ policy R1, cung cấp số đếm cho người duyệt workload. |
| Category outage giả lập 36 giờ | Training dropout cải thiện AP trung bình 0,01147 với CI hai ngày [−0,01220; 0,03442]. Ở clean, chênh lệch khoảng −0,00354. | Giữ thí nghiệm độ bền và kết quả âm; chưa đổi model phục vụ. |
| Weak labels Sparkov | 1% hoặc 10% fraud train được lộ, 3 mask, 19.935 giao dịch và 177 fraud ở kỳ đánh giá. Deviation-loss MLP thua weak-label tree ở 6/6 cấu hình. IF dùng unlabeled train đạt AP 0,22562. | Dừng cấu hình MLP này. Chênh lệch AP trung bình theo mask −0,14026 và −0,41139; không suy rộng sang mọi DevNet. |
| IEEE-CIS email/amount/missingness | 24 lượt fit, 79.073 ID riêng biệt và 2.715 fraud. CatBoost 0,41626 → 0,42173, CI của ΔAP [−0,00082; 0,01280]. XGBoost +0,00058, MLP −0,00006. | CatBoost tăng ở 3/4 fold, recall trung bình ở policy 1% tăng 0,3470 → 0,3531, nhưng không vượt gate AP. Giữ contract 62 feature. |

![Hiệu ứng ghép cặp trên cùng giao dịch và khoảng bootstrap có điều kiện](../../research/r2/figures/paired-effects.png)

Sparkov lấy bootstrap trong từng fold theo block lịch một hoặc hai ngày; tuần bảy ngày có block cuối ngắn khi lấy hai ngày. IEEE resample bảy cụm ngày trong từng tuần; có 400 draw và seed 841. Các khoảng mô tả độ nhạy khi thay trọng số ngày trong bốn tuần cố định. Lựa chọn model, cố định seed, số fold nhỏ, cùng thực thể qua thời gian và việc quan sát outer từ trước giới hạn ý nghĩa. Phép thử CatBoost được chỉ định chính trước fit; các so sánh XGBoost, MLP và stress mang tính mô tả, không có tuyên bố phát hiện đa giả thuyết với family-wise error được kiểm soát.
## 7. Hệ thống, khả năng lặp lại và rủi ro

Dữ liệu đã pin → adapter theo protocol → FeatureSession → fit/calibration/policy → Registry → ScoringSession → CLI/API/dashboard/batch. Core giữ feature order, phiên bản bundle, hash, ngưỡng và phép so inclusive. Một snapshot Core khác với một cây ghép của nhiều PR. Cả hai đã được kiểm trên nguồn riêng; CODEOWNER và hosted CI vẫn là gate của repository. Chính sách quyết định, model trust, khả năng khôi phục state lịch sử qua nhiều worker và SLA chưa có nghiệm thu production. [Kiến trúc và kiểm thử](../ARCHITECTURE.md)
QA từ score đã lưu tính lại 84 AP, 212 confusion matrix và sáu mask bằng một implementation khác. Đối chiếu Sparkov frozen trên macOS khớp bit cho 224.989 điểm mỗi profile. Linux fixture Cold lệch ở phép nhân affine thứ nhất của MLP trong khi preprocessed input khớp. Kết quả này khoanh vùng đường tính toán; chưa tách riêng BLAS, phần cứng và phiên bản build.  · [Phân tích Linux](../KNOWN_LIMITATIONS.md)

## 8. Kết luận và điều kiện cho nghiên cứu tiếp theo

Giá trị đo được lớn nhất là thông tin lịch sử hợp lệ trên Sparkov. Lợi ích kinh tế phải được kiểm trong điều kiện thu thập, độ trễ và ngân sách thật. Mở rộng schema IEEE bằng identity hoặc biến V cần xác nhận thời điểm sẵn có, join one-to-one bằng TransactionID và coverage ở cả train/serve. Nghiên cứu fairness cần bộ dữ liệu được cấp quyền, nhóm có support, FPR/TPR và calibration theo nhóm có khoảng bất định. Independent holdout phải có comparator, tiêu chí khóa trước khi mở, custodian và evaluator đủ thẩm quyền. Bốn model R1 tiếp tục là comparator; chương trình chưa có ứng viên R2 đủ bằng chứng thay chúng.

**Phụ lục bằng chứng.** Sổ tay thí nghiệm dẫn tới protocol, danh mục trial R1 và cách chạy demo. Hồ sơ freeze ghi hash và phạm vi xác minh. [262 trial R1](trial-index.csv) · [Bảng tài liệu và nguồn](literature/SOURCES.json)

### Chi phí của phương án giữ R1

Các model card lịch sử ghi bốn phép đo loopback P95 là 11,42 ms cho ULB, 9,19 ms cho Sparkov Cold, 14,37 ms cho History và 15,51 ms cho IEEE. Peak worker khi fit base lần lượt 519, 815, 1.400 và 1.736 MiB. Đây là phép đo local trên runtime ghi trong card, chưa bao gồm tải đồng thời của production. R2 Sparkov benchmark tiêu thụ peak process khoảng 1,37 GiB; 24 trial IEEE lưu thời lượng riêng và warning MLP. Vì chưa có ứng viên qua cổng AP/operational, chương trình dừng trước bước đóng bundle mới hoặc đo tail latency phục vụ của một candidate bị loại. Không có Pareto dominance được chứng minh xuyên dataset, phần cứng hoặc hóa đơn điều tra. [Model cards và artifact bytes](../model-cards)
