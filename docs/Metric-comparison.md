# KAN-34 - So sánh các cách chấm điểm mô hình khi gian lận rất hiếm

## Tóm tắt

Nhóm cần chấm điểm mô hình trong hai tình huống:

1. **Trong một dataset**: so các mô hình train và đánh giá trên cùng một dataset.
2. **Giữa nhiều dataset**: một mô hình học từ nhiều dataset rồi chạy trên một dataset **chưa từng được train**. Khi đó các dataset khác nhau về tỷ lệ gian lận (0,17%–3,5%), đơn vị tiền tệ và phân bố số tiền, nên chỉ một số chỉ số so sánh được với nhau.

| | Trong một dataset | So sánh giữa các dataset / dataset chưa train |
|---|---|---|
| **Chỉ số chính** | AP, Recall@K, Precision@K, Fraud Amount Recall@K | ROC AUC, Recall tại FPR cố định, AP lift (AP / tỷ lệ gian lận) |
| **Báo kèm** | ROC AUC, FPR và số cảnh báo sai, Precision / Recall / F1 tại ngưỡng đã chọn, tỷ lệ gian lận | AP, Recall@K, tỷ lệ gian lận, tỷ lệ cảnh báo thực tế khi dùng ngưỡng mang từ dữ liệu train |
| **Không ưu tiên** | Accuracy, Specificity, Balanced Accuracy | Precision@K, Fraud Amount Recall@K, số FP / FN tuyệt đối, Brier score |

---

## 1. Bốn ô cơ bản

Mỗi giao dịch, sau khi mô hình chấm điểm và so với một **ngưỡng** (ví dụ điểm ≥ 0,5 thì báo gian lận), rơi vào một trong bốn ô:

| | Mô hình báo **gian lận** | Mô hình báo **bình thường** |
|---|---|---|
| **Thực tế gian lận** | TP – bắt đúng | FN – bỏ sót |
| **Thực tế bình thường** | FP – báo nhầm | TN – bỏ qua đúng |

Hầu hết các chỉ số bên dưới chỉ là cách chia khác nhau giữa bốn ô này.

---

## 2. Ví dụ minh họa

Giả sử tập kiểm tra có **100.000 giao dịch, trong đó 200 vụ gian lận (0,2%)**. Nhân viên chỉ kịp kiểm tra **1.000 cảnh báo** (1% số giao dịch).

| | Mô hình A: "luôn báo bình thường" | Mô hình B: báo 1.000 giao dịch đáng ngờ nhất, bắt được 150 vụ |
|---|---:|---:|
| TP / FN | 0 / 200 | 150 / 50 |
| FP / TN | 0 / 99.800 | 850 / 98.950 |
| **Accuracy** | **99,80%** | 99,10% |
| Precision | – (không cảnh báo nào) | 15,0% |
| **Recall** | **0%** | **75,0%** |
| F1 | 0 | 0,25 |
| FPR (tỷ lệ báo nhầm) | 0% | 0,85% |

Mô hình A không bắt được vụ nào nhưng có Accuracy **cao hơn** mô hình B. Với các dataset của nhóm, mô hình "luôn báo bình thường" đạt Accuracy từ 96,5% (IEEE-CIS) đến 99,8% (ULB). Vì vậy Accuracy không phù hợp làm chỉ số chính.

---

## 3. So sánh từng chỉ số

### 3.1. Nhóm chỉ số dùng ngưỡng cố định

| Chỉ số | Công thức | Ý nghĩa dễ hiểu | Khi gian lận rất hiếm |
|---|---|---|---|
| **Accuracy** (độ chính xác) | (TP + TN) / tổng | Tỷ lệ giao dịch đoán đúng | **Không phù hợp làm chỉ số chính**: bị lấn át bởi số lượng rất lớn giao dịch bình thường (ví dụ ở mục 2) |
| **Precision** (độ tin cậy cảnh báo) | TP / (TP + FP) | Trong các cảnh báo, bao nhiêu % là gian lận thật | **Quan trọng**: phản ánh nhân viên phải xem bao nhiêu báo nhầm. Phụ thuộc ngưỡng |
| **Recall** (độ bao phủ) | TP / (TP + FN) | Bắt được bao nhiêu % vụ gian lận | **Quan trọng**: mục tiêu chính của bài toán. Phụ thuộc ngưỡng |
| **F1** | 2 × Precision × Recall / (Precision + Recall) | Trung bình hài hòa của Precision và Recall | Dùng được để đọc nhanh tại một ngưỡng, nhưng coi Precision và Recall quan trọng như nhau, trong khi thực tế thường không như vậy |
| **FPR** (tỷ lệ báo nhầm) | FP / (FP + TN) | Bao nhiêu % giao dịch bình thường bị báo nhầm | **Trông rất nhỏ** vì mẫu số lớn (0,85% trong ví dụ, nghĩa là 850 cảnh báo sai). Nên đọc kèm **số cảnh báo sai tuyệt đối** |
| **Specificity** | TN / (TN + FP) = 1 − FPR | Bao nhiêu % giao dịch bình thường được bỏ qua đúng | Luôn gần 100%, ít giúp phân biệt mô hình |
| **Balanced Accuracy** | (Recall + Specificity) / 2 | Trung bình độ đúng của hai lớp | Specificity gần 100% nên chỉ số này gần bằng (Recall + 1) / 2, ít thông tin hơn Recall. Không ưu tiên |

### 3.2. Nhóm chỉ số không cần chọn ngưỡng (đánh giá cả bảng xếp hạng)

Mô hình cho mỗi giao dịch một điểm. Các chỉ số dưới đây xét **toàn bộ thứ tự xếp hạng**, không phụ thuộc một ngưỡng cụ thể.

| Chỉ số | Ý nghĩa dễ hiểu | Mốc tham chiếu (mô hình không phân biệt được) | Khi gian lận rất hiếm |
|---|---|---|---|
| **ROC AUC** | Lấy ngẫu nhiên 1 giao dịch gian lận và 1 giao dịch bình thường: xác suất mô hình chấm giao dịch gian lận cao hơn | 0,5 | **Chưa phản ánh đầy đủ hiệu quả khi ngân sách cảnh báo thấp**: phần lớn điểm đến từ việc tách được rất nhiều giao dịch bình thường dễ nhận biết. Hai mô hình có ROC AUC 0,95 và 0,96 vẫn có thể khác nhau nhiều về số báo nhầm ở đầu danh sách |
| **AP** (Average Precision, xấp xỉ diện tích dưới đường Precision–Recall) | Đi dọc danh sách từ điểm cao xuống thấp; mỗi lần gặp một vụ gian lận, ghi lại Precision tại đó, rồi lấy trung bình | **Bằng tỷ lệ gian lận** của tập đánh giá (ví dụ 0,002 với tập 0,2%) | **Phù hợp nhất trong một dataset**: phạt nặng các báo nhầm nằm ở đầu danh sách, đúng chỗ nhân viên xem trước |
| **AP lift** | AP / tỷ lệ gian lận: mô hình tốt hơn mốc tham chiếu bao nhiêu lần | 1 | Giảm ảnh hưởng của tỷ lệ gian lận, dùng để so giữa các dataset (mục 4) |

**Mốc tham chiếu của AP trên từng dataset** (bằng tỷ lệ gian lận, tính trên toàn bộ dữ liệu có nhãn):

| Dataset | Tỷ lệ gian lận = mốc tham chiếu của AP |
|---|---:|
| ULB | 0,00173 |
| CardHistory-Fraud | 0,00424 |
| Sparkov | 0,00521 |
| Kaggle S6E11 | 0,01670 |
| IEEE-CIS (tập train) | 0,03499 |

Ví dụ: AP = 0,10 trên ULB (lift khoảng 58 lần) tốt hơn nhiều so với AP = 0,10 trên IEEE-CIS (lift khoảng 3 lần). Vì vậy AP luôn phải báo kèm tỷ lệ gian lận của tập đánh giá.

### 3.3. Nhóm chỉ số theo ngân sách cảnh báo K

Thực tế, ngân hàng không chọn ngưỡng "0,5" mà chọn **số cảnh báo nhân viên xử lý được** (ngân sách cảnh báo K). Mô hình xếp hạng mọi giao dịch, K giao dịch có điểm cao nhất được đưa đi kiểm tra.

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| **Recall@K** | Số vụ gian lận trong top K / tổng số vụ gian lận | Với sức người có hạn, bắt được bao nhiêu % vụ gian lận |
| **Precision@K** | Số vụ gian lận trong top K / K | Trong K cảnh báo, bao nhiêu % là thật (mức "đáng công" kiểm tra) |
| **Fraud Amount Recall@K** | Tổng giá trị các giao dịch gian lận trong top K / tổng giá trị giao dịch gian lận | Tỷ lệ **giá trị giao dịch gian lận nằm trong K cảnh báo**. Ưu tiên mô hình đưa được các vụ giá trị lớn lên đầu danh sách |

Trong ví dụ ở mục 2 (K = 1.000): Recall@K = 75%, Precision@K = 15%.

**Fraud Amount Recall@K không phải số tiền thực tế ngăn chặn được.** Số tiền thực tế còn phụ thuộc nhân viên có xử lý kịp không, giao dịch đã hoàn tất chưa và có hoàn tiền được không.

**Quy tắc khi dùng K:**
- Chốt K **trước** khi so sánh và dùng **cùng một K** cho mọi mô hình trên cùng tập đánh giá.
- Đề xuất: **K = 1% số giao dịch của tập đánh giá**, báo thêm K = 0,5% để xem kết quả có ổn định không. Với tập đánh giá chia theo ngày, có thể quy đổi thành "K giao dịch mỗi ngày".
- Ghi rõ cách xử lý khi nhiều giao dịch bằng điểm nhau ở vị trí thứ K (ví dụ giữ nguyên thứ tự thời gian).
- Khi tính Fraud Amount Recall@K, dùng **giá trị tuyệt đối** của số tiền: CardHistory-Fraud có 1.240.477 giao dịch hoàn tiền (số âm, khoảng 5%), nếu cộng cả số âm thì tỷ lệ có thể vượt 100%.

**Top-K khi đánh giá offline khác với cảnh báo khi chạy thật:**

| | Đánh giá offline (so mô hình) | Chạy thật (real-time) |
|---|---|---|
| Cách chọn cảnh báo | Xếp hạng **toàn bộ** tập đánh giá rồi lấy K giao dịch cao nhất | Mỗi giao dịch đến phải quyết định ngay, nên dùng **một ngưỡng cố định** |
| Ngưỡng | Không cần | Chọn trên **validation** sao cho số cảnh báo xấp xỉ K |
| Cần theo dõi | – | **Tỷ lệ cảnh báo thực tế**: dữ liệu mới thay đổi thì số cảnh báo có thể lệch xa K |

### 3.4. Recall tại FPR cố định

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| **Recall@FPR = x%** | Chọn ngưỡng sao cho tỷ lệ báo nhầm trên giao dịch bình thường không vượt x%, rồi đo Recall tại ngưỡng đó | "Nếu chấp nhận báo nhầm x% giao dịch bình thường thì bắt được bao nhiêu % gian lận" |

Recall và FPR đều tính **trong từng nhóm** (Recall trong nhóm gian lận, FPR trong nhóm bình thường), nên chỉ số này **không phụ thuộc tỷ lệ gian lận** của dataset. Đề xuất: FPR = 1% và 0,5%.

### 3.5. Nhóm chỉ số về độ tin cậy của xác suất (chỉ khi cần)

| Chỉ số | Ý nghĩa | Khi nào cần |
|---|---|---|
| **Brier score** / **Log loss** | Điểm của mô hình có đúng là xác suất không (điểm 0,8 thì khoảng 80% là gian lận thật) | Chỉ khi dashboard hiển thị "xác suất gian lận" cho người dùng hoặc dùng xác suất để tính chi phí. Không dùng để chọn mô hình phát hiện tốt nhất |

Lưu ý: dùng class weight hoặc lấy mẫu lại (SMOTE, undersampling) làm điểm của mô hình **không còn là xác suất thật**, dù khả năng xếp hạng vẫn tốt.

---

## 4. Chỉ số nào so sánh được giữa các dataset

Nhóm muốn một mô hình học từ nhiều dataset rồi chạy trên dataset chưa từng train. Để biết mô hình có "chuyển" sang dữ liệu mới tốt không, chỉ số phải **so sánh được giữa các dataset**. Các dataset của nhóm khác nhau ở ba điểm làm nhiều chỉ số không còn so sánh được:

| Khác biệt | Giá trị trên các dataset của nhóm |
|---|---|
| Tỷ lệ gian lận | 0,17% (ULB) đến 3,5% (IEEE-CIS), chênh khoảng 20 lần |
| Đơn vị tiền | EUR (ULB), USD (các bộ còn lại) |
| Phân bố số tiền | Trung vị 22 (ULB) đến 68,8 (IEEE-CIS); số tiền lớn nhất 6.873 (S6E11) đến 31.937 (IEEE-CIS); CardHistory-Fraud có số âm |

| Chỉ số | So sánh giữa dataset? | Lý do |
|---|---|---|
| **ROC AUC** | **Có** | Không phụ thuộc tỷ lệ gian lận và đơn vị tiền |
| **Recall@FPR (1%, 0,5%)** | **Có** | Recall và FPR đều tính trong từng nhóm, không phụ thuộc tỷ lệ gian lận |
| **AP lift** (AP / tỷ lệ gian lận) | **Có, kèm tỷ lệ gian lận** | Giảm phần lớn ảnh hưởng của tỷ lệ gian lận, nhưng không loại bỏ hoàn toàn: dataset có tỷ lệ gian lận thấp thì lift tối đa cao hơn. Luôn ghi tỷ lệ gian lận bên cạnh |
| Recall@K (K = % giao dịch) | Chỉ khi tỷ lệ gian lận gần nhau | Cùng K = 1% nhưng ULB có 0,17% gian lận còn IEEE-CIS có 3,5%: trên IEEE-CIS, K = 1% còn ít hơn số vụ gian lận nên Recall@K tối đa chỉ khoảng 29% |
| AP | Không | Mốc tham chiếu bằng tỷ lệ gian lận, khác nhau giữa các dataset |
| Precision@K | Không | Phụ thuộc trực tiếp vào tỷ lệ gian lận |
| **Fraud Amount Recall@K** | **Không, chỉ có ích trong một dataset** | Phụ thuộc đơn vị tiền, phân bố số tiền và giao dịch hoàn tiền của từng dataset; ở ULB gian lận có số tiền nhỏ hơn bình thường, ở Sparkov thì lớn hơn khoảng 8 lần |
| Số FP / FN / số cảnh báo tuyệt đối | Không | Phụ thuộc kích thước tập đánh giá |
| Precision / Recall / F1 tại ngưỡng | Không | Ngưỡng chọn trên dataset này không mang nghĩa giống nhau trên dataset khác |
| Brier score / Log loss | Không | Phụ thuộc tỷ lệ gian lận; trên dataset mới, xác suất cần được hiệu chỉnh lại |

**Cách đánh giá trên dataset chưa từng train:**
- Lần lượt để riêng **một dataset làm dữ liệu chưa train**, train trên các dataset còn lại, rồi chấm trên dataset để riêng.
- Báo **ROC AUC, Recall@FPR và AP lift** trên dataset để riêng, đặt cạnh kết quả của mô hình train trực tiếp trên dataset đó để thấy mức giảm khi chuyển sang dữ liệu mới.
- Nếu mang **ngưỡng** từ dữ liệu train sang, báo thêm **tỷ lệ cảnh báo thực tế** và FPR thực tế trên dataset mới, vì chúng có thể khác xa mục tiêu.

---

## 5. Phân loại: tập trung, lưu ý hay không ưu tiên

### Tập trung

| Chỉ số | Dùng khi | Lý do |
|---|---|---|
| **AP** | Trong một dataset | Đánh giá cả bảng xếp hạng, nhạy với báo nhầm ở đầu danh sách, không cần chọn ngưỡng. **Chỉ số chính** để so mô hình trên validation |
| **Recall@K** | Trong một dataset | Với sức người có hạn, bắt được bao nhiêu vụ |
| **Precision@K** | Trong một dataset | Mỗi cảnh báo có đáng công kiểm tra không |
| **Fraud Amount Recall@K** | Trong một dataset | Giá trị giao dịch gian lận nằm trong K cảnh báo |
| **ROC AUC** | Giữa các dataset | Không phụ thuộc tỷ lệ gian lận |
| **Recall@FPR (1%, 0,5%)** | Giữa các dataset | Không phụ thuộc tỷ lệ gian lận, sát với cách vận hành hơn ROC AUC |
| **AP lift** | Giữa các dataset | Đưa AP về cùng mốc so sánh |

### Lưu ý (báo cáo kèm)

| Chỉ số | Lý do |
|---|---|
| **Tỷ lệ gian lận và số vụ gian lận trong tập đánh giá** | Bắt buộc báo kèm mọi kết quả. Tập có ít vụ gian lận (ví dụ holdout của ULB khoảng 75 vụ) thì kết quả dao động mạnh: bắt thêm hoặc sót 5 vụ đã làm Recall thay đổi khoảng 7% |
| **FPR, số FP, FN và số cảnh báo** | FPR luôn nhỏ; số tuyệt đối (ví dụ 850 cảnh báo sai) mới phản ánh khối lượng công việc |
| **Precision, Recall, F1 tại ngưỡng đã chọn** | Khi đưa mô hình vào dashboard cần một ngưỡng cụ thể; ngưỡng phải chọn trên **validation**, không chọn trên holdout |
| **ROC AUC trong một dataset** | Để so với kết quả bên ngoài (điểm Kaggle của IEEE-CIS và S6E11 đều tính bằng ROC AUC) |
| **Brier score** | Chỉ khi cần điểm là xác suất thật |

### Không ưu tiên

| Chỉ số | Lý do |
|---|---|
| **Accuracy** | Mô hình "luôn báo bình thường" vẫn đạt 96,5–99,8% trên các dataset của nhóm (mục 2) |
| **Specificity** | Luôn gần 100% |
| **Balanced Accuracy** | Ít thông tin hơn Recall khi Specificity gần 100% |

---

## 6. Cách tính trong Python

```python
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def at_k(y_true, scores, k, amounts=None):
    """Precision@K, Recall@K và (nếu có số tiền) Fraud Amount Recall@K.

    - K lớn hơn số giao dịch thì dùng toàn bộ giao dịch (k_used trong kết quả).
    - Không có vụ gian lận, hoặc tổng giá trị gian lận bằng 0, thì Recall tương ứng là None.
    - Số tiền lấy giá trị tuyệt đối để giao dịch hoàn tiền (số âm) không làm tỷ lệ vượt 100%.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if y_true.shape != scores.shape or y_true.ndim != 1:
        raise ValueError("y_true và scores phải là mảng 1 chiều cùng độ dài")
    if k < 1:
        raise ValueError("K phải lớn hơn hoặc bằng 1")
    k_used = min(int(k), len(y_true))

    top = np.argsort(-scores, kind="stable")[:k_used]        # K giao dịch điểm cao nhất
    tp = int(y_true[top].sum())
    n_fraud = int(y_true.sum())
    out = {
        "k_used": k_used,
        "tp": tp,
        "fp": k_used - tp,
        "fn": n_fraud - tp,
        "precision@k": tp / k_used,
        "recall@k": tp / n_fraud if n_fraud > 0 else None,
    }
    if amounts is not None:
        amounts = np.abs(np.asarray(amounts, dtype=float))
        fraud_amount = amounts[y_true == 1].sum()
        caught_amount = amounts[top][y_true[top] == 1].sum()
        out["fraud_amount_recall@k"] = caught_amount / fraud_amount if fraud_amount > 0 else None
    return out


def recall_at_fpr(y_true, scores, max_fpr=0.01):
    """Recall khi tỷ lệ báo nhầm trên giao dịch bình thường không vượt max_fpr."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    neg = np.sort(scores[y_true == 0])[::-1]
    pos = scores[y_true == 1]
    if len(neg) == 0 or len(pos) == 0:
        return None
    allowed_fp = int(np.floor(max_fpr * len(neg)))
    threshold = neg[allowed_fp] if allowed_fp < len(neg) else -np.inf
    # Chỉ báo gian lận khi điểm lớn hơn hẳn ngưỡng, nên FPR thực tế không vượt max_fpr
    return float((pos > threshold).mean())


fraud_rate = y_val.mean()
ap = average_precision_score(y_val, scores)
results = {
    # Trong một dataset
    "ap": ap,
    **at_k(y_val, scores, k=int(0.01 * len(y_val)), amounts=amount_val),   # K = 1%
    # Giữa các dataset
    "roc_auc": roc_auc_score(y_val, scores),
    "recall@fpr=1%": recall_at_fpr(y_val, scores, 0.01),
    "recall@fpr=0.5%": recall_at_fpr(y_val, scores, 0.005),
    "ap_lift": ap / fraud_rate,
    "fraud_rate": fraud_rate,
}

# Tại ngưỡng chọn trên validation (dùng cho dashboard)
y_pred = (scores >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
at_threshold = {
    "alerts": int(tp + fp), "tp": int(tp), "fp": int(fp), "fn": int(fn),
    "fpr": fp / (fp + tn),
    "precision": tp / (tp + fp) if tp + fp > 0 else None,
    "recall": tp / (tp + fn) if tp + fn > 0 else None,
}
```

---

## Nguồn tham khảo

- scikit-learn: [`average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), [`roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), [Precision–Recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html).
- Takaya Saito và Marc Rehmsmeier. *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 2015. [doi:10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432)
- Yann-Aël Le Borgne và cộng sự. [*Reproducible Machine Learning for Credit Card Fraud Detection – Practical Handbook*](https://fraud-detection-handbook.github.io/fraud-detection-handbook/), chương 4 (Performance metrics).
- [Temporal-split-checklist.md](Temporal-split-checklist.md): cách chia tập đánh giá theo thời gian và giữ nguyên tỷ lệ gian lận tự nhiên.
