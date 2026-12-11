# Bảo vệ kỹ thuật · Ghi chú diễn giả

> Tài liệu lưu lại kết quả và trạng thái tại thời điểm nghiên cứu. Một số dẫn chiếu đến bằng chứng nội bộ được lược bỏ. Xem trạng thái phát hành và các gói tải tại [Full Research Release](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1).

### 1. Một policy từ Registry đến dashboard

0:30. Ghi rõ hai đối tượng: Core-owned source và cây ghép 193 file dùng kiểm tích hợp.

Claim IDs: CORE.

### 2. Bảo toàn index trước khi thay code

0:40. 116 SHA đối chiếu riêng. Checkpoint Sol ban đầu vẫn nguyên. Không dùng worktree cũ cho thao tác commit/push.

Claim IDs: CORE.

### 3. Chặn dữ liệu ngoài phạm vi trước khi parse

0:45. Phân biệt quyền nghiên cứu trên historical prefix với quyền team-v3. Maturity giả lập không tạo timestamp nhãn thật.

Claim IDs: R2-IEEE · CORE.

### 4. Chỉ cập nhật history sau cùng timestamp

0:45. Minh họa (1,1,2). Dòng thứ hai không thấy dòng thứ nhất; dòng thứ ba thấy hai dòng.

Claim IDs: PARITY · R2-SP-HISTORY.

### 5. Calibrator và threshold có hai nhiệm vụ

0:45. Hỏi tại sao AP có thể giữ nguyên trong khi FP/TP đổi. Mở ảnh policy khi cần.

Claim IDs: R1-CANDIDATES · R1-POLICY.

### 6. Registry kiểm chứng identity trước khi chấm

0:40. Hash cần mốc tin cậy; checksum do cùng nguồn tự khai không chứng minh publisher trust.

Claim IDs: CORE · PARITY.

### 7. Hoán vị dòng có thể làm sai bootstrap

0:50. Trình bày vì sao cùng eval ID vẫn chưa đủ. Report v1 thiếu lineage phải giữ nhãn lịch sử.

Claim IDs: CORE.

### 8. Bốn profile đi qua năm đường phục vụ

0:45. Nêu probe biên dùng score tiêm có chủ đích; các score fixture khác đến từ model thật.

Claim IDs: PARITY.

### 9. Linux khác từ phép nhân affine đầu

0:45. Tách source integrity, bitwise, numerical và decision agreement. Không tự đặt epsilon.

Claim IDs: LINUX.

### 10. Đóng gói theo ancestry của PR #15

0:45. Phần workflow phụ thuộc fixtures mới của #15 nên cần phối hợp thứ tự tích hợp.

Claim IDs: CORE · GITHUB.

### 11. Điều kiện chuyển sang vận hành

0:35. Chỉ dẫn mở RELEASE_HANDOFF và bằng chứng.

Claim IDs: CORE · GITHUB.
