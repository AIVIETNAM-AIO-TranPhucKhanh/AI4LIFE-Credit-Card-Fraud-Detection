# Dependency strategy

| Nhóm | File | Phạm vi |
|---|---|---|
| Core inference | `inference.txt` | pandas/NumPy, SciPy/scikit-learn/joblib, CatBoost/XGBoost và runtime ABI. Không cài test/Streamlit/Torch để chạy CLI. CatBoost kéo một số thư viện plot bắc cầu. |
| API | `api.txt` | Inference + FastAPI/Pydantic/Uvicorn. |
| Dashboard | `dashboard.txt` | Streamlit client; phục vụ qua API chạy riêng hoặc cùng env. |
| Training | `training.txt` | Inference + LightGBM cho Core training/baseline tương thích. |
| Visualization | `visualization.txt` | Matplotlib headless. |
| Testing | `test.txt` | Tổ hợp integration + pytest/Ruff/HTTPX. Dùng cho workflow kiểm synthetic. |
| Research | `research.txt` | Test stack + Jupyter/tooling. Torch 2.9.1 ở macOS arm64. |

Cài Python 3.11 và native OpenMP theo nền tảng. Với macOS đã kiểm bằng Miniforge libomp, có thể dùng `DYLD_FALLBACK_LIBRARY_PATH=/path/to/miniforge-lib` để wheel tìm thấy thư viện. Wheel macOS có các platform tags riêng. Cho Linux Debian/Ubuntu, cài `libgomp1`. Môi trường verification dùng CPU. Linux x86_64 dùng `xgboost-cpu==3.2.0` với import `xgboost` và version tương ứng. Linux aarch64 dùng distribution `xgboost==3.2.0`; wheel có thể kéo NCCL dù đường scoring dùng CPU. [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.2.0/install.html)

`locks/` có SHA-256 cho wheel, đủ transitive pins cho inference/test ở macOS arm64 và Linux CPU x86_64/aarch64, cộng research lock macOS. Cài một lock với `python -m pip install --require-hashes --only-binary=:all: -r requirements/locks/<lock>.txt`. Sau đó dùng `pip check`. Root `requirements-core.txt` và `requirements-dashboard.txt` giữ đường dẫn CI team nhận diện. Dùng locks nếu cần tái lập đúng closure, các file nhóm mô tả pins trực tiếp. Linux nghiên cứu Torch là extra riêng cần môi trường CPU được phép. Không cần Torch cho bốn bundle frozen.
