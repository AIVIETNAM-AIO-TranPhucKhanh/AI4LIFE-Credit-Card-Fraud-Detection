# Changelog

## v0.2.0-integration-rc2 · Candidate bàn giao môn học

- Hợp nhất v3 data producer với Core, workflow và visualization theo thứ tự phụ thuộc.
- Thêm bài thực hành dữ liệu synthetic từ catalog đến CLI, API và dashboard, kèm notebook không có output lưu sẵn.
- Giữ nguyên các định danh, threshold và điều kiện xác minh exact của R1. Tag/release chờ phê duyệt.

## v0.2.0-integration-rc1

- Dựng source ở thư mục riêng từ archive đã xác thực, baseline `a31951fb6e52e0d8b7cb5503fc3c50342c616034`. Đưa R1 runtime, source research cần cho reproducibility, tests và cấu hình vào source allowlist. Giữ module paths của pickle và artifact identity.
- Thêm frozen registry mode với explicit version, trusted digest và đường đọc được ghim. Thay kết nối CLI/API bằng lựa chọn registry dùng chung. Legacy local registry vẫn hỗ trợ training mới và default pointer.
- Thêm catalog hẹp hơn cho train/validation, xác minh pin/bytes/clock/IDs trước dùng nhãn. Tách lệnh chia full dataset sang nguồn lịch sử; giữ module acquisition cho regression có kiểm soát.
- Giữ schema comparison tương thích với PR #13, plot adapter từ #14. Export score kind, artifact SHA, threshold operator và fixed counts riêng. Thêm operational acceptance với criteria truyền vào, ví dụ zero-alert/known-good, và figure fixed policy.
- Tách dependency layers, pin closure theo platform và ghi rõ XGBoost CPU trên Linux x86_64. Đưa lookup đường dẫn lịch sử ra cấu hình môi trường và thêm notebook replay tool chỉ dùng aggregate.
- Nối evidence extension, source migration map và bộ prompt cho năm sản phẩm sau. Giữ frozen metrics/experiment IDs tại tham chiếu khoa học gốc.

Đây là bản local RC để team review. Bản workspace kèm source migration map và regression report trong `handover/`.
