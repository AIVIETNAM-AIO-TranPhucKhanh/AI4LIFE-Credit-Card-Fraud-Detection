# Inference contract

CLI global options đứng trước subcommand. Dùng `--registry PATH --frozen` hoặc env như README. `single` nhận JSON object raw fields (và `--history` file JSON array cho Sparkov History). `batch` nhận CSV cho các sự kiện độc lập, `replay` nhận CSV theo thời gian và giữ state theo stream. Dùng đường dẫn output chưa tồn tại. Lỗi input/replay làm fail toàn file trước publish.

```sh
python -m scripts.predict batch --dataset ulb --version opt-r1-ulb-platt --input batch.csv --output decisions.csv
python -m scripts.predict replay --dataset sparkov --version opt-r1-sparkov-history-platt \
  --input chronological.csv --chunk-size 2 --output replay-decisions.csv
```

HTTP request Sparkov Cold (synthetic unlabelled).

```json
{
  "dataset": "sparkov",
  "version": "opt-r1-sparkov-cold-platt",
  "transaction": {
    "trans_num": "synthetic-1",
    "trans_date_trans_time": "2020-01-01 12:00:00",
    "cc_num": "synthetic-card",
    "merchant": "m",
    "category": "food_dining",
    "amt": 8.0
  }
}
```

- `GET /health` báo service và registry size, `GET /models` cho discovery. `POST /predict` trả `transaction_id,dataset,feature_profile,model_name,model_version,risk_score,applied_threshold,review_alert,decision`. `POST /predict/batch` dùng `transactions`; CSV endpoint dùng `text/csv` và query `dataset,version,replay`. History explicit khác replay stream và chỉ cùng card, strict-past. Không tự đổi cold/history.
- `review_alert` dùng **score >= threshold**. Bằng ngưỡng là manual review. R1 score là Platt retrospective probability estimate; raw model có review priority semantics. Aggregate report chứa explicit `score_kind`, `threshold_operator`, `artifact_sha256`, `n_alerts` và confusion tách top-K.
- API giới hạn 2 MiB / 1.000 rows. 422 schema, missing fields, invalid values/clock/profile và JSON keys. 404 nếu model/version không được phép hoặc chưa có. 503 nếu bundle integrity fail. 413 size và 415 media. Lỗi integrity có signal trong server log mà không đưa raw payload.
- Streamlit tại loopback kết nối API qua `AI4LIFE_API_PORT`. AppTest chạy qua HTTP thật trong verification. Fixture có quyết định review synthetic không có fraud labels; dùng để kiểm implementation, không dùng làm metric.

[Registry](MODEL_REGISTRY_GUIDE.md) · [Data contracts](DATA_AND_FEATURE_CONTRACTS.md)
