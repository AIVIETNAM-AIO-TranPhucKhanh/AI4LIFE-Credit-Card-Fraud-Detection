# Phản biện nghiên cứu · Ghi chú diễn giả

> Tài liệu lưu lại kết quả và trạng thái tại thời điểm nghiên cứu. Một số dẫn chiếu đến bằng chứng nội bộ được lược bỏ. Xem trạng thái phát hành và các gói tải tại [Full Research Release](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1).

### 1. Lợi ích nào còn lại khi giữ nguyên cohort?

0:35. Mở bằng việc cùng AP nhưng thay cohort không cho cùng câu hỏi.

Claim IDs: R2-SP-HISTORY · R2-IEEE.

### 2. Chín họ, mười một cấu hình xếp hạng

0:55. Hằng số ở phần phương pháp dùng số họ. Phân biệt bất nhất trong mô tả với cáo buộc tính sai bảng.

Claim IDs: PAPER-RANK.

### 3. R1 đã tìm kiếm đến mức nào?

0:45. Chiếu ID trial trong experiment handbook. Đủ để freeze trong scope, không chứng minh tối ưu toàn cục.

Claim IDs: R1-SEARCH.

### 4. Ba dataset, bốn cách quan sát

0:45. Trình bày sự khác nhau giữa benchmark phát hành và fixture do nhóm tạo.

Claim IDs: R1-CANDIDATES.

### 5. Thách thức trong câu hỏi về ngưỡng

0:40. Phân biệt oracle ROC của eval với threshold chọn ở kỳ trước.

Claim IDs: R1-POLICY · R2-SP-TRANSFER.

### 6. Sparkov có bốn kỳ evaluation tách nhau

0:45. Inner HPO nằm trong train. Class support và hash ID được kiểm trước so sánh.

Claim IDs: R2-SP-HISTORY · R2-SP-HPO.

### 7. History có lợi, tìm thêm lá chưa chắc có lợi

0:45. XGBoost R1 có lịch sử fit riêng. So score trên cùng ID đủ cho mô tả deployment candidate, không cô lập hiệu ứng từng thuật toán.

Claim IDs: R2-SP-HISTORY · R2-SP-HPO.

### 8. Recall tăng có chi phí điều tra

0:50. Báo cả tử số và giá phải trả. Không chọn policy dựa trên TP outer.

Claim IDs: R2-SP-TRANSFER.

### 9. Cùng weak labels, hai cách học khác nhau

0:45. Giữ oracle-clean training tách riêng; không suy rộng negative pilot cho toàn họ DevNet.

Claim IDs: R2-SP-WEAK.

### 10. Bảo vệ khi category bị mất

0:40. Hỏi làm sao biết missingness ngoài đời theo đúng cơ chế stress này.

Claim IDs: R2-SP-STRESS.

### 11. IEEE-CIS có 24 lượt fit ghép cặp

0:50. Nêu 79.073 giao dịch, 2.715 fraud. Kết quả này không trả lời lợi ích của bảng identity.

Claim IDs: R2-IEEE.

### 12. Bất định phụ thuộc cách lấy mẫu

0:40. Nếu tuỳ chọn thêm giả thuyết sau khi thấy outer, cần chỉ rõ exploratory và cần confirmation.

Claim IDs: R2-SP-HISTORY · R2-IEEE.

### 13. Bất định thay đổi cách chọn feature

0:45. Nêu đường zero, nhấn rằng conditional interval dùng hai ngày ở Sparkov và một ngày ở IEEE. Chỉ history có khoảng hoàn toàn dương trong bốn contrast ở hình.

Claim IDs: R2-SP-HISTORY · R2-SP-HPO · R2-SP-STRESS · R2-IEEE.

### 14. Phán quyết cho các ứng viên

0:40. Chốt các hạn chế theo người có quyền giải quyết. Trả lời câu hỏi bằng score/commit thực.

Claim IDs: R1-CANDIDATES · GITHUB.
