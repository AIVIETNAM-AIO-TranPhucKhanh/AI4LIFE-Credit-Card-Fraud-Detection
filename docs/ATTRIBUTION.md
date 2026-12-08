# Nguồn dữ liệu, đóng góp và phạm vi phân phối

AI4LIFE ghi nhận tác giả theo lịch sử Git và các PR Data Pipeline #12, CI #13, Visualization #14, Core #15, Dashboard #17. Các điều khoản dữ liệu bên dưới áp dụng theo nguồn tương ứng. Quyền phân phối mã dự án do các bên có quyền quản lý.

| Nguồn | Tác giả và quyền truy cập |
|---|---|
| ULB Credit Card Fraud Detection | Machine Learning Group, Université Libre de Bruxelles và Worldline. Kaggle ghi ODbL cho database, DbCL cho nội dung và dẫn các bài của Dal Pozzolo cùng cộng sự. [Metadata gốc và các trích dẫn](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) · [ODbL](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/) |
| Sparkov | Dataset mô phỏng của Kartik Shenoy trên Kaggle dùng công cụ Sparkov của Brandon Harris. Metadata Kaggle ghi CC0. [Nguồn](https://www.kaggle.com/datasets/kartik2112/fraud-detection) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| IEEE-CIS Fraud Detection | IEEE-CIS và Vesta. Người dùng được cấp quyền đọc điều khoản và lấy dữ liệu qua tài khoản của mình. [Competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) |

Bắt đầu từ [bài thực hành](COURSE_QUICKSTART.md) cho luồng cài, train và chạy inference bằng giao dịch synthetic. Khi dùng dữ liệu thật, yêu cầu đúng snapshot, metadata và SHA-256 qua custodian theo [protocol manifest](TEAM_DEVELOPMENT_PROTOCOL.md). Frozen model artifacts theo [Registry Guide](MODEL_REGISTRY_GUIDE.md).
