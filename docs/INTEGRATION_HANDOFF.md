# Bàn giao Core cho tích hợp nhóm

Snapshot đã đọc lại ngày 08/12/2026. `main` là `00b72028fee62ddccfea0c5903d499723c9f7006`. Core đã fast-forward từ `a31951fb6e52e0d8b7cb5503fc3c50342c616034` lên `6a91a1e3ee757fba74cc59a075200a91dd9f00b5`. Cây tích hợp để review nằm tại [PR #18](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/18). RC1 là implementation Core chuẩn. Owner đã chấp thuận đóng Development Research đối với archive R1 theo biên nhận riêng. Quyết định đó chỉ áp dụng trong phạm vi research freeze. Các hồ sơ F04 ghi pending tại thời điểm lập trước quyết định.

| PR | Head đã dùng | Điểm cần review cùng Core |
|---|---|---|
| [#12](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/12) | `435befb39938c6bfa0833c9cc7b4b526bca39700` | Producer manifest v3. Data Owner phát hành danh sách pin từ nguồn tin cậy và xác nhận phạm vi cho phép. Core dùng adapter development-only, giữ logic R1 trong module riêng. |
| [#13](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/13) | `af48db84e82808f3f0bcf2cdf3f2497e91c1556c` | Tách structural report khỏi policy acceptance. Dùng một job `test` trên lock, không bỏ qua lint hay pytest exit 5. |
| [#14](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/14) | `971bd881f786e15d9fd60d070cd47163c20967f4` | Có #13 trong ancestry. Giữ smoke PNG cho Top-K, PR curve và report theo fold, thêm biểu đồ fixed threshold riêng. |
| [#15](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/15) | `6a91a1e3ee757fba74cc59a075200a91dd9f00b5` | Core, API, CLI, reference UI và hạ tầng thí nghiệm development. Nghiệm thu các protocol nghiên cứu mới riêng với việc đưa code vào review. |
| [#17](https://github.com/AIVIETNAM-AIO-TranPhucKhanh/AI4LIFE-Credit-Card-Fraud-Detection/pull/17) | `b12bb2c0d5889357edd9c54d8f1dad68bf643510` | Tác giả giữ UI, nối `open_registry` và `scoring_session`, kiểm report envelope theo registry/manifest, pin Plotly 7.2.0 theo lock đã thử. #17 chứa #15 trong ancestry. |

Thứ tự đã kiểm trong lần ghép **#12 → #13 → #14 → #15 → #17**. Sau #12, dùng producer của nhóm ở `training_data.py` và `scripts/split_datasets.py`. Các loader native lịch sử dùng `r1_protocol.py` và `legacy_training_data.py` khi cần. Khi tiền đề được squash, người giữ PR sau đối chiếu delta phạm vi trước khi cập nhật đầu nhánh. Máy cá nhân có thể kiểm cây ghép trong checkout riêng.

Yêu cầu CI trên tree tích hợp gồm install theo SHA lock, `pip check`, Ruff và pytest nghiêm, notebook khóa học synthetic, structural report, fixture biết tạo cảnh báo, fixture zero-alert bị policy reject, và smoke PNG. Policy thật cần người có thẩm quyền chốt ngưỡng, recall, capacity và eligibility. Linux bitwise replay tiếp tục là điều kiện riêng của replay chính xác. Sai số score và parity quyết định phải được báo tách biệt. Hosted CI, đánh giá final holdout và release là các mốc riêng.

[Protocol development của nhóm](TEAM_DEVELOPMENT_PROTOCOL.md) · [Hợp đồng inference](INFERENCE_CONTRACT.md)
