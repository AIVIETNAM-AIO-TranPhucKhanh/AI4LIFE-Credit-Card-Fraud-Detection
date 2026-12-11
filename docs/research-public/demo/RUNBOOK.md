# Demo local · Từ transaction đến manual review

Thiết lập Python 3.11 và tải registry đã kiểm checksum theo [hướng dẫn Full Research Release](../../FULL_RESEARCH_RELEASE.md). Từ thư mục gốc của repository, trong môi trường đã đặt `AI4LIFE_REGISTRY`, kiểm bốn model bằng lệnh sau.

```sh
python -m verification.verify_serving --registry "$AI4LIFE_REGISTRY"
```

Bảng dưới ghi lại buổi diễn tập Core trên fixture synthetic. Dùng hướng dẫn sau bảng để chạy demo trên bản release công khai.

| Mốc | Trình bày | Quan sát từ buổi diễn tập |
|---|---|---|
| 0:00–1:00 | Kiểm exact commit, bốn version, SHA estimator và metadata trước load. | Smoke trả 12 fixture/profile, cả bốn digest khớp trên macOS. |
| 1:00–2:00 | ULB normal và manual review trên hai fixture không gán nhãn. | Negative score xấp xỉ 9,89×10⁻¹⁰, positive 0,85833178; ngưỡng 0,02631135. Năm giao diện cho cùng hai quyết định. |
| 2:00–3:00 | Sparkov Cold so với History theo từng version và fixture riêng. Dùng history đúng thẻ trước target, thử cùng timestamp. | History negative 0,00133986, positive 0,99989624. API từ chối history cùng timestamp với 422. Hai fixture/profile không phải cặp để kết luận gain do history. |
| 3:00–4:00 | Mở kết quả CLI batch và HTTP replay; hiển thị ngưỡng dạng hex. | Các cột score nằm cạnh nhau trong lượt diễn tập đã lưu. Probe kiểm nhánh quyết định ngay trước, đúng và ngay sau ngưỡng cho false/true/true; score boundary được tiêm có chủ ý trong test. |
| 4:00–5:00 | Gửi payload thiếu field, unknown field, malformed JSON. Sau đó xem tác động một unseen category. | Invalid key/nonfinite/duplicate JSON trả 422. Category mới hợp schema ở Sparkov/IEEE trả 200; không suy ra chất lượng ranking từ mã HTTP. |
| 5:00–6:00 | Mở số đếm TP/FP thật ở bảng R1 và bảng AP so model R2 trên cùng giao dịch. | Phân biệt local manual_review flag, ground truth và hành động điều tra thực tế. Có thể dùng hai hình nghiên cứu dưới đây làm màn dự phòng. |

[Hiệu ứng feature trên development](../../../research/r2/figures/paired-effects.png) · [Workload theo policy budget](../../../research/r2/figures/operating-frontier.png)

**Đọc một giao dịch cùng người xem.** Chọn model_version trước, chỉ vào threshold_hex rồi risk_score thực từ API và quyết định. Với batch/replay, đối chiếu đúng transaction cuối và cùng state. Phần explainability dùng feature ablation trên matched development ở hình paired-effects; nó trả lời liệu thêm cả nhóm biến có giúp ranking, không phải lời giải thích nhân quả cho một giao dịch. So sánh model sử dụng cùng period và config trong Experiment Handbook. Nếu host không sẵn sàng, dùng kết quả rehearsal, hình và số liệu đã lưu, nói rõ đây là bản chạy ghi trước. Presenter/Owner duyệt phạm vi audience và tự ký xác nhận buổi trình bày nếu cần.

**Chạy dashboard và API.** Dùng lệnh Streamlit và Uvicorn trong hướng dẫn Full Research Release. Chọn đúng dataset và model version. Dữ liệu nhập thử có provenance synthetic; màn hình lịch sử hiển thị số liệu aggregate. Để dừng từng tiến trình, nhấn Ctrl+C trong terminal tương ứng.
