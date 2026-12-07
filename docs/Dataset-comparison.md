# KAN-29 · So sánh bộ dữ liệu Credit Card Fraud Detection

**Tóm tắt.** Dùng ULB-Worldline làm benchmark ban đầu, Sparkov để nghiên cứu hành vi giao dịch và IEEE-CIS để đánh giá trên dữ liệu thực tế. Sparkov có mã thẻ, thời gian và danh mục điểm bán. IEEE-CIS có thông tin thiết bị và nhiều cột ẩn danh. Mỗi bộ có schema và bộ đặc trưng riêng, nên huấn luyện và đánh giá riêng.

## Bảng so sánh tám bộ dữ liệu

| Dataset và nguồn | Loại dữ liệu | Số giao dịch | Cột | Gian lận | Đặc trưng và hạn chế | License |
| --- | --- | ---: | ---: | ---: | --- | --- |
| [Sparkov](https://www.kaggle.com/datasets/kartik2112/fraud-detection) Kartik Shenoy · 2020 | Mô phỏng | 1.852.394 | 23 | 0,521% | Mã thẻ, thời gian, điểm bán và tọa độ. Hành vi được tạo theo kịch bản mô phỏng. | [CC0 1.0](https://api.kaggle.com/v1/datasets/view/kartik2112/fraud-detection) |
| [IEEE-CIS](https://www.kaggle.com/competitions/ieee-fraud-detection/data) Vesta / IEEE-CIS · 2019 | Thực tế | 590.540 train<br>506.691 test | 394/434 | 3,499% | Thiết bị, email, nhóm mã thẻ, thời gian tương đối. Nhiều trường ẩn danh, bảng định danh thưa. | [Điều khoản Kaggle, chỉ dùng phi thương mại](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) |
| [ULB–Worldline](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) Giao dịch 09/2013 · bản Kaggle cập nhật 2018 | Thực tế | 284.807 | 31 | 0,173% | 28 biến PCA, số tiền, thời gian tương đối. Chỉ hai ngày và thiếu mã nối lịch sử thẻ. | [ODbL 1.0 cho cơ sở dữ liệu, DbCL 1.0 cho nội dung](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) |
| [CardHistory-Fraud](https://huggingface.co/datasets/toloka/CardHistory-Fraud) Toloka · 2026 | Mô phỏng | 24.937.300 | 19 | 0,424% | Lịch sử thẻ, kênh, điểm bán và kịch bản. Dùng chung dữ liệu nền với TabFormer. | [Apache 2.0](https://huggingface.co/datasets/toloka/CardHistory-Fraud#licence-and-attribution) |
| [Kaggle Playground S6E11](https://www.kaggle.com/competitions/playground-series-s6e11/data) Kaggle · 2026 | Tổng hợp | 699.960 train<br>299.984 test | 26/25 | ≈1,67% | Thiết bị, kênh và xác thực. Thiếu khóa nối lịch sử và dấu thời gian đầy đủ. | [Điều khoản cuộc thi Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11/rules) |
| [Financial Transactions](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) ComputingVictor · 2024 | Mô phỏng | 13.305.915<br>8.914.963 có nhãn | 12/13 | 0,1495% | Nối giao dịch với thẻ, khách hàng và MCC. 67% giao dịch có nhãn. | [Apache 2.0](https://api.kaggle.com/v1/datasets/view/computingvictor/transactions-fraud-datasets) |
| [IBM TabFormer](https://github.com/IBM/TabFormer/tree/main/data/credit_card) IBM Research · 2021 | Mô phỏng | 24.386.900 | 15 | 0,122% | Lịch sử theo thẻ, thời gian, kênh và mã lỗi. Gian lận mô phỏng có lệch địa lý. | [Apache 2.0](https://github.com/IBM/TabFormer/blob/main/LICENSE) |
| [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/simulated-data-raw) Le Borgne và cs. · 2021 | Mô phỏng | 1.754.155 | 9 | 0,837% | Mã khách, mã thiết bị đầu cuối, thời gian và ba kịch bản. Thiếu kênh và MCC. | [Chưa thấy giấy phép riêng trong repo dữ liệu](https://github.com/Fraud-Detection-Handbook/simulated-data-raw) |

Số cột gồm ID và nhãn (nếu có). Cặp số cột của IEEE-CIS là trước và sau khi nối định danh, của S6E11 là train và test, của Financial Transactions là trước và sau khi gắn nhãn. Tỷ lệ gian lận của IEEE-CIS và S6E11 tính trên train, còn Financial Transactions tính trên phần có nhãn.

ULB-Worldline ghi nhận giao dịch thẻ trong hai ngày của tháng 9/2013. Kaggle có bản đầu từ năm 2016 và cập nhật bản hiện tại vào năm 2018. [Lịch sử phiên bản trên Kaggle](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud)

**PCA** kết hợp các biến gốc thành các biến số mới để giảm số chiều dữ liệu. **MCC** là mã phân loại ngành nghề của điểm bán, ví dụ 5411 cho cửa hàng tạp hóa hoặc siêu thị và 5812 cho nhà hàng.

## Giao dịch mẫu và cấu trúc dữ liệu

### Sparkov

Sáu dòng trích từ `fraudTrain.csv` minh họa các cột nghiệp vụ dễ đọc. Nhãn `is_fraud` bằng 1 cho giao dịch gian lận. [Nguồn Sparkov trên Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

| `trans_date_trans_time` | `category` | `amt` | `is_fraud` |
| --- | --- | ---: | ---: |
| 2019-01-01 00:00:18 | `misc_net` | 4,97 | 0 |
| 2019-01-01 00:00:44 | `grocery_pos` | 107,23 | 0 |
| 2019-01-01 00:00:51 | `entertainment` | 220,11 | 0 |
| 2019-01-01 00:01:16 | `gas_transport` | 45,00 | 0 |
| 2019-01-02 01:06:37 | `grocery_pos` | 281,06 | 1 |
| 2019-01-02 01:47:29 | `gas_transport` | 11,52 | 1 |

### ULB-Worldline

Sáu dòng trích từ `creditcard.csv`. `Time` là số giây từ giao dịch đầu, `Class` là nhãn. Hai cột PCA được làm tròn đến ba chữ số thập phân. [Nguồn ULB-Worldline trên Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| `Time` (giây) | `V1` | `V2` | `Amount` | `Class` |
| ---: | ---: | ---: | ---: | ---: |
| 0 | -1,360 | -0,073 | 149,62 | 0 |
| 0 | 1,192 | 0,266 | 2,69 | 0 |
| 1 | -1,358 | -1,340 | 378,66 | 0 |
| 1 | -0,966 | -0,185 | 123,50 | 0 |
| 406 | -2,312 | 1,952 | 0,00 | 1 |
| 472 | -3,044 | -3,157 | 529,00 | 1 |

Mỗi bảng chọn bốn giao dịch hợp lệ và hai giao dịch gian lận để minh họa cả hai nhãn.

### IEEE-CIS

- **Bảng giao dịch** có `TransactionID`, thời gian tương đối `TransactionDT`, số tiền `TransactionAmt`, nhóm sản phẩm `ProductCD`, các cột `card1`-`card6` và các biến ẩn danh. Nhãn `isFraud` có trong train. [Mô tả dữ liệu](https://www.kaggle.com/competitions/ieee-fraud-detection/data)
- **Bảng định danh** có `TransactionID`, `DeviceType`, `DeviceInfo` và các cột định danh đã mã hóa. Nối trái theo `TransactionID` để giữ cả giao dịch thiếu bản ghi định danh.

Điều khoản IEEE-CIS chỉ cho phép dùng dữ liệu **phi thương mại**, gồm nghiên cứu và giáo dục. Giữ dữ liệu gốc, file mẫu và file đã xử lý trên máy cá nhân. Repo công khai chỉ lưu mã tải và mô tả dữ liệu. **Đức Anh** chịu trách nhiệm tải bộ dữ liệu này. [Điều khoản cuộc thi IEEE-CIS](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)

## Đặc trưng hành vi trên Sparkov

### Phạm vi bản chạy thử

Bản chạy thử tạo đặc trưng dùng **25.000 dòng đầu của `fraudTrain.csv` gốc**, từ 01/01 đến 15/01/2019, khoảng **14,5 ngày**. Có **224 giao dịch gian lận (0,896%)** và không đại diện cho toàn bộ bộ dữ liệu. Có 12.106 giao dịch trong bảy ngày đầu, khi cửa sổ 7 ngày chưa đủ lịch sử quan sát. Mẫu ngẫu nhiên do script tạo phục vụ kiểm thử đọc dữ liệu. Khi huấn luyện chính thức, dùng train gốc với validation tách theo thời gian và giữ test gốc để đánh giá.

| Nhóm đặc trưng | Số biến | Biến đầu vào |
| --- | ---: | --- |
| **Số tiền và thời điểm** | 3 | Số tiền, giờ trong ngày, thứ trong tuần. |
| **Bối cảnh điểm bán** | 2 | Danh mục và khoảng cách từ địa chỉ chủ thẻ đến điểm bán. |
| **Tần suất và tổng chi** | 6 | Số giao dịch và tổng tiền trong từng cửa sổ 1 giờ, 24 giờ và 7 ngày. |
| **Lệch khỏi thói quen** | 4 | Trung bình và độ lệch chuẩn số tiền 7 ngày, tỷ số so với trung bình, thời gian từ giao dịch trước. |
| **Mức độ quen thuộc với điểm bán** | 5 | Số điểm bán khác nhau trong 24 giờ và 7 ngày, điểm bán mới, số giao dịch cùng điểm bán và cùng danh mục trong 7 ngày. |
| **Tổng** | **20** | Số biến nghiệp vụ trước khi mã hóa danh mục. |

### Lịch sử giao dịch và mã hóa danh mục

Với giao dịch tại thời điểm `t`, tính đặc trưng lịch sử từ các giao dịch của cùng thẻ có thời gian **nhỏ hơn `t`**. Ví dụ, cửa sổ 7 ngày lấy từ `t - 7 ngày` đến ngay trước `t`. Áp dụng cùng quy tắc cho train, validation và test. Giữ `is_fraud` làm nhãn và chỉ dùng thông tin có sẵn tại thời điểm chấm điểm.

Trong 20 đặc trưng có một cột danh mục. One-hot biến mỗi danh mục đã học thành một cột. Cột khớp danh mục của giao dịch nhận 1, các cột còn lại nhận 0.

| Danh mục giao dịch | Siêu thị | Xăng xe | Du lịch |
| --- | ---: | ---: | ---: |
| Siêu thị | 1 | 0 | 0 |
| Xăng xe | 0 | 1 | 0 |
| Du lịch | 0 | 0 | 1 |

Chỉ `fit` bộ mã hóa trên train rồi dùng cùng bộ mã hóa để `transform` validation và test. Với `OneHotEncoder(handle_unknown="ignore")`, danh mục mới cho cả nhóm cột one-hot bằng 0. Mẫu thử có 14 danh mục. Nếu train có đủ 14 và giữ cả 14 cột, đầu vào có **19 cột còn lại + 14 cột one-hot = 33 cột**. [Tài liệu OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)

## Kết quả từ hai nghiên cứu

**FinFraudBench** Đồ thị CreditCard-Fraud dựng từ Sparkov. Tệp đồ thị xử lý sẵn đang được giữ lại trong thời gian phản biện. [Bài nghiên cứu](https://arxiv.org/html/2608.15177v1)

**Bài về trọng số theo số tiền** Thử trên Sparkov và IEEE-CIS. Kết quả trên Sparkov ủng hộ dùng biến tần suất và tỷ số số tiền so với lịch sử chi tiêu. [Bản arXiv v2](https://arxiv.org/html/2607.14686v2)

## Dữ liệu tại Việt Nam

Trong phạm vi khảo sát, chưa tìm thấy bộ dữ liệu công khai của ngân hàng Việt Nam có giao dịch thẻ cấp dòng, nhãn gian lận đã xác nhận, tài liệu làm sạch và quyền sử dụng rõ ràng.

## Kết luận và đề xuất bộ dữ liệu

1. **ULB-Worldline** làm benchmark ban đầu trên giao dịch thực đã ẩn danh.
2. **Sparkov** dùng để nghiên cứu 20 đặc trưng hành vi theo thẻ. Chạy thử trên lát cắt nhỏ rồi dùng các tệp train và test gốc cho thử nghiệm chính thức.
3. **IEEE-CIS** dùng để đánh giá trên giao dịch thực với schema riêng. Huấn luyện và đánh giá riêng trên phần có nhãn, chia theo thời gian.
