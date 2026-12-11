# Bảo vệ AI4LIFE

> Tài liệu lưu lại kết quả và trạng thái tại thời điểm nghiên cứu. Một số dẫn chiếu đến bằng chứng nội bộ được lược bỏ. Xem trạng thái phát hành và các gói tải tại [Full Research Release](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1).

[Bộ điều hành, 8 slide](executive.pdf) · [Ghi chú](executive-notes.md) · [Bộ kỹ thuật, 11 slide](technical.pdf) · [Ghi chú](technical-notes.md) · [Bộ nghiên cứu, 14 slide](research.pdf) · [Ghi chú](research-notes.md)

## Đối thoại khoa học · 6 phút

**0:00–1:00 · Hội đồng.** “History thêm gần 0,10 AP. Có nên thay model ngay?” — “Đó là chênh lệch feature ở cùng LightGBM cố định. Trên đúng 79.593 giao dịch, tuned LightGBM History đạt 0,93838 trong khi R1 XGBoost History đạt 0,96661. Kết luận có thể bảo vệ là nên giữ context strictly past khi cung cấp được. Model R2 chưa vượt comparator.” [R2 Sparkov](../../../research/r2/aggregate-review.json)

**1:00–2:15 · Phản biện.** “Bốn fold dương có phải bốn nguồn độc lập?” — “Bốn tuần cùng nguồn, có thể cùng thẻ. Chúng tôi bootstrap theo block trong fold, dùng cùng sample cho hai mô hình. Khoảng hai ngày [0,06239; 0,13167] có điều kiện trên bốn tuần và hai mô hình đã fit.” Hỏi tiếp về thẻ xuất hiện lại; trả lời cần entity-aware sensitivity và nhiều nguồn độc lập nếu muốn tổng quát.

**2:15–3:30 · Hội đồng.** “Bài báo IEEE-CIS dùng nhiều biến hơn và báo AUC-PRC cao hơn. Sao không nhập bảng identity?” — “Phép chia, cách tích phân PR và thông tin đầu vào khác nhau. Pilot của chúng tôi giữ cùng cohort, thêm tám biến transaction-only, ΔAP +0,00547 ở CatBoost, chưa đạt +0,01. Bảng identity cần pin, cardinality và bằng chứng as-of trước khi đo.”

**3:30–4:45 · Phản biện.** “Có tính sai Nemenyi trong bài chính không?” — “Mô tả dùng hằng số của chín họ, nhưng có mười một cấu hình. Khi xét rounding và ràng buộc tổng hạng, cả sáu hàng Table 8 tương thích với K=11. Chưa có raw ranks để kết luận bảng tính sai.” [Tái tính](../literature/rank_sensitivity.json)

**4:45–6:00 · Hội đồng.** “Thế nào là kết quả âm có giá trị sử dụng?” — “Cùng weak-label masks, deviation-loss MLP thua cây ở sáu cặp. Do đó dừng cấu hình này, giữ kết quả và budget để người khác không chạy lại. Tuyên bố giới hạn ở một tuần và hai tỷ lệ nhãn.”

## Đối thoại kỹ thuật và vận hành · 6 phút

**0:00–1:00.** “CI xanh cả năm PR có thể merge chưa?” — “Các job xanh gắn với năm head cũ. Local Core chưa push và combined mang patch riêng. Ruleset còn CODEOWNER và required test. Phải kiểm SHA cuối, quyền các CSV cũ và review mới.”

**1:00–2:15.** “Vì sao cả hai interface ra cùng quyết định mà Linux fail?” — “Trong 12 Cold fixtures, 5 điểm chênh sau Platt và không điểm nào qua ngưỡng theo hướng ngược. Trên Linux tiêu chí exact SHA vẫn fail. Trace chỉ ra sai khác đầu tiên ở affine product lớp đầu; chưa đủ chứng minh BLAS là nguyên nhân duy nhất.” [Trace](../../KNOWN_LIMITATIONS.md)

**2:15–3:30.** “Có thể siết budget ULB xuống 0,1%?” — “Trong bảng cũ, 429 → 49 hồ sơ làm mất 4 TP và giảm 376 FP ở cohort này. Cần chi phí bỏ sót, năng lực điều tra và kỳ xác nhận khác để chọn policy. Ngưỡng R1 hiện giữ nguyên.” [Policy frontier](../../model-cards/r1-validation.json)

**3:30–4:45.** “Nếu stream restart giữa hai row cùng timestamp?” — “Cần khôi phục state và watermark sao cho cả nhóm tie cùng nhìn prefix cũ. Demo replay local chứng minh semantics trên fixture; không có chứng nhận phục hồi state phân tán. Trước production cần thiết kế persistence và replay idempotent cùng kiểm tải.”

**4:45–6:00.** “Có thể mở holdout ngay để xác nhận?” — “Quyết định độc lập cần custodian, evaluator, thời điểm khóa comparator, mức maturity và tiêu chí kinh doanh. Owner chấp thuận Development Research Freeze, quyền này không bao gồm mở holdout.” [Biên nhận](../R1_FREEZE.md)

## Ngân hàng câu hỏi để luyện thêm

| Câu hỏi | Thành phần trả lời cần đủ |
|---|---|
| 1. Khi nào AP bằng prevalence? | Constant scores, ties grouped, hai lớp; so Dummy theo từng fold. |
| 2. Vì sao AP khác trapezoidal PR-AUC? | Weight Δrecall tại mốc và nội suy hình thang; nêu quy ước trong bảng. |
| 3. Khi nào Platt giữ ranking? | Slope dương, biến đổi đơn điệu; ties và precision máy. |
| 4. Vì sao Top-K tốt mà zero alert? | Ranking và threshold độc lập; schema/policy hai lệnh CI. |
| 5. Tại sao IEEE 0,5821 lịch sử và 0,5260 R1 chưa quyết định model? | Cohort/fit/full-train, calibration, threshold, provenance và scope. |
| 6. Có thể dùng cutoff chọn trên eval để ước lượng recall khi deploy? | Oracle curve mang tính mô tả; cần threshold fit trước evaluation. |
| 7. Làm sao chống ID leakage ở feature frequency? | Fit train-only hoặc strictly prior; temporal split chưa đủ. |
| 8. Xử lý hai giao dịch cùng thẻ cùng clock? | Read prior state, transform cả nhóm, commit sau; giữ invariance theo chunk. |
| 9. Vì sao không áp maturity bảy ngày cho ULB? | Horizon khoảng hai ngày, thiếu confirmation timestamps; thừa nhận infeasible. |
| 10. Sáu BAF variant có nghĩa là sáu replication? | Cùng nguồn và generator; phụ thuộc. |
| 11. FPR ratio gần 1 có chứng minh fairness? | Kiểm TPR, calibration, n và prevalence từng nhóm; tránh proxy suy diễn. |
| 12. Weakly supervised khác genuine-only thế nào? | Việc lọc theo ground truth đã sử dụng thông tin nhãn. |
| 13. R2 stress có chứng minh lỗi hệ thống thực tế? | Mô phỏng missing category; đo theo giả định outage và so clean. |
| 14. Vì sao cắt context ảnh hưởng GRU? | Hidden state, presence bit, partial padding; so cùng feature/time. |
| 15. Hệ thống có tự chặn thanh toán không? | Runtime tạo review flag local; chưa có dispatch, SLA hay quyền production. |
| 16. Checksum joblib có đủ để tin một gói tải về? | Hash phải tới từ kênh tin cậy; môi trường phải tương thích ABI. |
| 17. Tại sao bản baseline Cold/History có cùng số hàng? | Cùng retrospective outer; thông tin khác theo profile. |
| 18. Nếu quyền ba CSV cũ chưa rõ? | Bundle chỉ chứa delta không có CSV. Maintainer/Data Owner xử lý quyền trước distribution. |
| 19. Đã xác nhận independent generalization chưa? | Outer development đã được quan sát; không có independent test mới. |
| 20. Quyết định nào sẽ thay đổi nếu có S1–S3? | Có thể xác minh split, HPO, metrics, full ranks và fairness points; dùng protocol mới khi cần fit. |

Các phiên trên là kịch bản tập với câu trả lời dựa trên bằng chứng. Nhật ký demo có lần chạy máy thật; việc một người trình bày đã nói đúng thời lượng và được hội đồng chấp thuận thuộc biên nhận riêng.
