# Hồ sơ Development Research Freeze R1

Owner chấp thuận đóng giai đoạn Development Research ngày 06/12/2026 với định danh `v0.2.0-research.1-freeze.1`, sau khi kiểm phục hồi F04 PASS. SHA-256 của archive gốc là `0928b85cd67ec07bd8658d8fadfd735b86ded8e1fc1ace0fb37b0fca9092392c`. Baseline lịch sử là `a31951fb6e52e0d8b7cb5503fc3c50342c616034`.

## Định danh bốn model đã khóa

| Profile | Fitted bundle | Ngưỡng decimal | Ngưỡng hex |
| --- | --- | ---: | --- |
| ULB | Random Forest + Platt | 0.026311345376405684 | `0x1.af15c7f9f2744p-6` |
| Sparkov Cold | MLP + Platt | 0.7305009517808382 | `0x1.7604388330eefp-1` |
| Sparkov History | XGBoost + Platt | 0.9678663462806266 | `0x1.ef8c2d80593e3p-1` |
| IEEE-CIS | CatBoost + Platt | 0.961532107813475 | `0x1.ec4defba39c3bp-1` |

Bốn bundle giữ nguyên estimator, preprocessing, calibrator và quy tắc `score >= threshold`. [Danh mục freeze](frozen-candidates.json) ghi version, parent, feature profile và digest của từng ứng viên. Trường `registry_path` trỏ vào cấu trúc của archive công khai. [Manifest trong mã nguồn](../../config/frozen-release.json) pin các hash và ngưỡng mà trình xác minh sử dụng.

## Bằng chứng phục hồi và phạm vi

- Lượt phục hồi F04 trên macOS arm64 với Python 3.11.18 khớp 1.914 SHA-256 trước và sau khi kiểm. Bốn vector development khớp bit, tổng cộng 594.961 lượt chấm. Sparkov Cold và History chấm cùng cohort Sparkov, mỗi profile 224.989 lượt.
- Lượt F04 trên fixture phục hồi khớp ngưỡng và quyết định qua API, batch/replay, CLI và dashboard. Hồ sơ gốc ghi 114 test đạt trong môi trường nghiên cứu tại thời điểm freeze. Số test tích hợp hiện hành thuộc bản phát hành riêng.
- Linux AMD64 vẫn không đạt exact digest với Sparkov Cold. Chức năng inference và parity trên fixture có phạm vi riêng. Xem [giới hạn theo nền tảng](../KNOWN_LIMITATIONS.md).
- Kết quả thuộc development hồi cứu. Final holdout vẫn khóa. Dữ liệu nguồn chịu điều khoản của từng nhà cung cấp. Xem [nguồn và quyền dữ liệu](../DATASET_SOURCES.md).

## Tải và xác minh

Tải `AI4LIFE-R1-frozen-registry.tar.gz` và `SHA256SUMS` từ [release công khai](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/releases/tag/v0.2.0-full-research.1). [Hướng dẫn tải và chạy](../FULL_RESEARCH_RELEASE.md) có bước kiểm SHA-256, cấu hình registry và khởi động CLI, API, dashboard từ checkout sạch.

Hồ sơ này công bố định danh và kết quả phục hồi của bản freeze. Archive gốc chứa bản sao bằng chứng nội bộ, output ở cấp giao dịch và wheel của bên thứ ba. Kho phát hành công khai chứa registry, báo cáo validation được duyệt và các artifact nghiên cứu có quyền phân phối.
