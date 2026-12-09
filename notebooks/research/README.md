# Notebook nghiên cứu AI4LIFE

Dùng Python 3.11 và môi trường theo [Dependency strategy](../../requirements/README.md). Chọn research lock phù hợp khi có sẵn. Các notebook cần Jupyter/IPython, NumPy, pandas, Matplotlib và scikit-learn. Hai bài 03 và 05 còn gọi trực tiếp hàm Core trên checkout hiện tại. Mở từ thư mục gốc repository hoặc `notebooks/research/`, chọn kernel của môi trường và chạy lần lượt từ đầu.

| Notebook | Nội dung | Dữ liệu đầu vào |
|---|---|---|
| 03–06 | Metrics và threshold, EDA, feature contract, giải thích mô hình | Giao dịch và điểm giả lập. Không có bước fit mô hình. |
| 07–08 | So sánh development trước freeze và pilot GRU Sparkov | Bảng aggregate lịch sử trích từ freeze R1. |
| 09–13 | Ablation, calibration, policy, stress, sequence và benchmark | Bảng/trace aggregate được chọn để diễn giải thử nghiệm. |

[Các bảng aggregate và SHA-256 nguồn](aggregate/manifest.json) mô tả file đầu vào của nhóm 07–13. Các figure được tạo trong notebook khi chạy. Các bản gốc cùng output lịch sử thuộc bộ hồ sơ R1 và có hướng dẫn trong [Reproducibility](../../docs/REPRODUCIBILITY_GUIDE.md). Xem [bài thực hành synthetic đầu cuối](../01-synthetic-core.ipynb) để tập chạy fit, registry và inference có kiểm soát.

Số liệu 07–13 thuộc development hồi cứu. Bảng thời gian và reliability loại các nhóm không đủ hỗ trợ trong gói này, nên có thể khác bố cục bảng trong notebook lịch sử. Kết quả không đại diện cho independent holdout hoặc hiệu quả production.

- [Historical snapshots and publication scope](historical/README.md) for selected original cells and aggregate documentary outputs.
