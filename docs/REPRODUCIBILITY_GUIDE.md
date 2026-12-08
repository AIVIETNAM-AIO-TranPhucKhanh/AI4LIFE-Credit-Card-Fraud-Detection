# Reproducibility

## Source-only verification

Cài lock có hash theo [Dependency Strategy](../requirements/README.md). Chạy `pip check`, `ruff check .`, `pytest -q -ra -p no:cacheprovider`. Bộ synthetic train nhỏ minh họa native loader/fit/export, registry integrity và report/plots. Kích hoạt test plots bằng `MPLBACKEND=Agg`. Workflow Ubuntu trong source chạy synthetic. Status từng PR và container local là hai loại evidence khác nhau.

## Private freeze verification

Thực hiện [restore](MODEL_REGISTRY_GUIDE.md) trước. Từ source RC cùng runtime, chạy:

```sh
python -m verification.verify_frozen --restored "$RESTORED"
python -m verification.verify_serving --registry "$AI4LIFE_REGISTRY"
python -m verification.replay_notebooks --restored "$RESTORED" --output "$FRESH_NOTEBOOK_OUTPUT"
```

`verify_frozen` được cấp `--ulb "$AUTHORIZED_ULB" --sparkov-train "$AUTHORIZED_SPARKOV" --ieee "$AUTHORIZED_IEEE"` để tái chấm 4 development vectors. ULB/IEEE đọc đúng development prefix theo manifest rồi kiểm mốc clock. IEEE chỉ mở member `train_transaction.csv`. Sparkov chỉ official train đã xác thực fingerprint. Cờ `--report-differences` thu đủ chênh lệch, digest khác vẫn exit nonzero. Verification chỉ ghi hash/aggregate, không xuất row scores hoặc labels.

## Research và notebooks

Các mã runner R1 có trong source candidate để định vị logic. Để tái hiện lịch sử cần private sources/parents và quyền phù hợp. Cấu hình `AI4LIFE_HISTORICAL_REPO` cho source evidence có `experiments/finalization`, `AI4LIFE_RESEARCH_RUN` cho output mới, `AI4LIFE_R1_BASELINE_REGISTRY` cho registry v0.1.1 được quyền, `AI4LIFE_ORIGINAL_CHECKOUT` chỉ dùng cho historical preservation, và `AI4LIFE_ULB_DEVELOPMENT_SOURCE`, `AI4LIFE_SPARKOV_TRAIN_SOURCE`, `AI4LIFE_IEEE_DEVELOPMENT_SOURCE` cho input. Các historical scripts kiểm nguồn và thêm output mới; giữ working directory theo docs lịch sử cho runners dùng relative paths. Scope RC chạy replay và aggregate notebooks; không tái chạy tuning.

09–13 replay bằng aggregate copy, kernel từ môi trường research, figures và output notebook chỉ ghi vào thư mục mới. 03–08 có notebook catalog và chỉ dẫn dependencies, source scope, quyền và lịch sử. Giữ cả notebooks gốc và results in place. Custodian cung cấp notebook catalog cùng freeze khi quyền truy cập đã được duyệt. Bắt đầu với [notebook thực hành synthetic](../notebooks/01-synthetic-core.ipynb) để kiểm luồng public.
