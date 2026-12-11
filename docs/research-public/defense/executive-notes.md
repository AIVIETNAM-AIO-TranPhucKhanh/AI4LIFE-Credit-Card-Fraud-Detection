# Báo cáo điều hành · Ghi chú diễn giả

> Tài liệu lưu lại kết quả và trạng thái tại thời điểm nghiên cứu. Một số dẫn chiếu đến bằng chứng nội bộ được lược bỏ. Xem trạng thái phát hành và các gói tải tại [Full Research Release](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1).

### 1. Khi nào đưa một giao dịch vào hàng đợi?

0:35. Mở bằng một quyết định vận hành: điều tra viên nhận bao nhiêu hồ sơ, bắt được bao nhiêu fraud? Giải thích đây là retrospective development; chưa có hiệu quả vận hành thực.

Claim IDs: R1-CANDIDATES · R2-SP-HISTORY.

### 2. Một mô hình cho từng cách nhận giao dịch

0:45. Bốn hàng model có ba nguồn. AP lịch sử hai profile Sparkov có thể so theo cùng ID; không xếp hạng ba dataset theo độ khó từ bảng này.

Claim IDs: R1-CANDIDATES.

### 3. Hàng đợi ULB vượt ngân sách danh nghĩa

0:50. Trình bày đúng số đếm trước phần trăm. Hỏi người nghe có chấp nhận chi phí điều tra biên không; chưa có điều kiện nghiệp vụ đã ký.

Claim IDs: R1-POLICY.

### 4. Lịch sử thẻ mang thêm thông tin

0:45. Nhấn điều kiện dữ liệu strictly past và cùng thẻ. Không nhân hai profile thành hai quan sát độc lập.

Claim IDs: R2-SP-HISTORY.

### 5. Tám biến mới của IEEE chưa đủ để đổi schema

0:35. XGBoost và MLP không cho tín hiệu lớn hơn. Tránh so với 0,5260 của R1 vì fit size và cửa sổ khác.

Claim IDs: R2-IEEE.

### 6. Hệ thống trả được quyết định qua năm đường gọi

0:45. Chỉ đúng SHA, threshold và trạng thái test. Minh họa ULB score 0,85833 ở fixture dương; fixture không chứng minh phát hiện fraud thật.

Claim IDs: CORE · PARITY · LINUX.

### 7. Một ngân sách review có thể tạo hai kiểu đánh đổi

0:40. Đọc TP trên trục đứng và FP trên trục ngang. ULB có hai điểm ngang TP khác xa về FP; IEEE tăng số fraud bắt được khi tăng queue.

Claim IDs: R1-POLICY.

### 8. Quyết định cần nhóm dự án

0:45. Kết thúc với ba người ra quyết định; không trình bày local GO như quyết định release.

Claim IDs: GITHUB · CORE.
