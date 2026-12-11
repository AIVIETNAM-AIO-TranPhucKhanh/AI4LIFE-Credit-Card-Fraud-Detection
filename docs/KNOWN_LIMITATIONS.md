# Giới hạn

- Research là development hồi cứu. Outer đã từng được xem, ULB/IEEE historical suffix từng có exposure. Independent holdout cần cohort độc lập có maturity, comparator và authorization riêng.
- AP và offline Top-K khác fixed-threshold workload. ULB vượt ngân sách nominal trên outer. IEEE chỉ bắt 240/3.042 fraud ở policy đã khóa. Unknown category stress Sparkov Cold có suy giảm. Kết quả synthetic serving chỉ chứng minh behavior trên fixture.
- 16 Sparkov first-history transactions đều fraud trong cohort lịch sử, không ước lượng FPR cold-start từ nhóm đó. Sparkov History cần context hợp lệ, state hiện in-memory theo request hoặc replay stream. Durable state, TTL, monitoring, recovery và SLO thực còn mở.
- Source lock và private CPU ABI là evidence theo nền tảng đã chạy. Exact cross-platform floats cần kiểm riêng. Joblib cần trusted artifact root; local checksums cần digest từ trusted source.
- Live PR #12–15 và readiness được khóa tại snapshot trong [Integration Handoff](INTEGRATION_HANDOFF.md). CI combined hosted và human acceptance vẫn cần team; chốt #13 operational gate bằng business-approved criteria.
- Windows native chạy được, nhưng có các giới hạn sau:
  - Chưa có lock có hash, cài theo pin trực tiếp. CODEOWNER đã báo xác minh phần kiểm hash PowerShell 5.1 với file mẫu. Lượt Windows 11/Python 3.11.18 của #20 kiểm cài `requirements/data.txt` và khóa acquisition.
  - Chưa chạy `verification.verify_frozen` hay `verification.verify_serving` với bốn fitted R1 trên Windows. Chưa có số liệu Windows về digest, chức năng inference hoặc parity quyết định.
  - Trên macOS arm64/Python 3.11.18 với hash lock đã kiểm suy luận CLI/API/dashboard cho cả bốn bundle. Linux Sparkov Cold exact digest từng FAIL; kiểm chức năng và quyết định là kết quả riêng.
  - `mkdir(mode=0o700)` không giới hạn quyền truy cập trên NTFS. Thư mục output nhận ACL thừa kế từ thư mục cha, nên hãy đặt workspace private trong thư mục chỉ người chạy mới truy cập được.
  - Catalog chặn symlink và junction bằng `lstat`, sau đó đối chiếu định danh file sau khi mở. Cách này thay cho `O_NOFOLLOW`, vốn không có trên Windows.
  - Test chặn symlink cần bật Developer Mode.
  - `benchmark_development` đo peak memory bằng Peak Working Set, nên số liệu không so trực tiếp được với `ru_maxrss` trên macOS/Linux.
- Quyền chuyển giao dataset, weights, notebook outputs và bundle raw data do custodian quản lý. Chỉ dataset đã phép mới đi vào catalog development. Model lock và thresholds được giữ nguyên.
