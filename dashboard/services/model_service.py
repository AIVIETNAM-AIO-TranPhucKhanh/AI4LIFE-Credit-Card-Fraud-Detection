# Tìm mô hình cục bộ, kiểm tra các đặc trưng đầu vào và tính điểm rủi ro.
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.services.data_service import LABELS, ROOT, Dataset, Fields


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    path: Path | None = None
    revision: tuple[int, int] = (0, 0)

    @property
    def demo(self) -> bool:
        return self.path is None


PATTERN = Model("Pattern baseline · demo", "pattern")
AMOUNT = Model("Amount baseline · demo", "amount")


def model_catalog(root: Path = ROOT) -> list[Model]:
    suffixes = {".pkl", ".pickle", ".joblib", ".json", ".ubj"}
    candidates = {p for p in root.iterdir() if p.is_file() and p.suffix.lower() in suffixes}
    for directory in ("models", "src/models", "artifacts"):
        candidates.update(
            p for p in (root / directory).rglob("*") if p.is_file() and p.suffix.lower() in suffixes
        )
    result = []
    for path in sorted(candidates):
        if path.stem.lower().startswith(("scaler", "encoder", "preprocessor", "manifest")):
            continue
        if path.suffix.lower() == ".json":
            with path.open("rb") as stream:
                if b'"learner"' not in stream.read(8192):
                    continue
        kind = "xgboost" if path.suffix.lower() in {".json", ".ubj"} else "sklearn"
        stat = path.stat()
        result.append(
            Model(path.relative_to(root).as_posix(), kind, path, (stat.st_mtime_ns, stat.st_size))
        )
    return [*result, PATTERN, AMOUNT]


@st.cache_resource(show_spinner=False, max_entries=6)
def load_model(model: Model):
    if model.kind == "xgboost":
        from xgboost import XGBClassifier

        estimator = XGBClassifier()
        estimator.load_model(model.path)
        return estimator, None
    # Chỉ nạp tệp mô hình từ danh sách đã tìm trong thư mục dự án.
    bundle = joblib.load(model.path)
    if isinstance(bundle, dict):
        estimator = bundle.get("pipeline", bundle.get("model"))
        return estimator, bundle.get("feature_names")
    return bundle, None


def _baseline(frame: pd.DataFrame, fields: Fields, kind: str) -> np.ndarray:
    amount = np.log1p(np.abs(frame[fields.amount].to_numpy(dtype=float)))
    if kind == "amount":
        signal = (amount - np.log1p(600)) * 1.5
    else:
        signal = 0.62 * amount - 4.45
        if fields.family == "ULB":
            for col, weight in (("V14", 0.72), ("V12", 0.44), ("V17", 0.25)):
                if col in frame:
                    values = pd.to_numeric(frame[col], errors="coerce").fillna(0).to_numpy(dtype=float)
                    signal += weight * np.clip(-values, -3, 12)
        elif fields.family == "Sparkov" and "trans_date_trans_time" in frame:
            clock = pd.to_datetime(frame["trans_date_trans_time"], errors="coerce", utc=True)
            signal += 0.85 * clock.dt.hour.isin([22, 23, 0, 1, 2, 3]).to_numpy()
    return 1 / (1 + np.exp(-np.clip(signal, -35, 35)))


def score(model: Model, frame: pd.DataFrame, fields: Fields) -> np.ndarray:
    if model.demo:
        return _baseline(frame, fields, model.kind)
    try:
        estimator, specified = load_model(model)
        if not callable(getattr(estimator, "predict_proba", None)):
            raise TypeError("This artifact needs a binary classifier or pipeline with predict_proba.")
        features = specified if specified is not None else getattr(estimator, "feature_names_in_", None)
        if features is None:
            raise ValueError("Save input names in feature_names_in_ or in a bundle with feature_names.")
        names = list(features)
        if set(names).intersection(LABELS):
            raise ValueError("The model input contract includes a target label.")
        source = frame
        if "amount" in names and "amount" not in source:
            source = source.assign(amount=source[fields.amount])
        missing = [str(col) for col in names if col not in source]
        if missing:
            raise ValueError(f"Missing model inputs: {', '.join(missing[:8])}.")
        classes = list(estimator.classes_)
        positives = [i for i, label in enumerate(classes) if label == 1 or str(label) == "1"]
        if len(classes) != 2 or len(positives) != 1:
            raise ValueError("The classifier must have two classes and a fraud class labeled 1.")
        output = np.asarray(estimator.predict_proba(source.loc[:, names]), dtype=float)
        if output.shape != (len(frame), 2):
            raise ValueError("The classifier returned an unexpected probability matrix.")
        scores = output[:, positives[0]]
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("The model returned a score outside [0, 1] or a non-finite value.")
        return scores
    except Exception as error:
        # Chuẩn hóa lỗi thư viện để giao diện có thể báo tên mô hình gặp sự cố.
        raise ValueError(f"{model.name}: {error}") from error


@st.cache_data(show_spinner=False, max_entries=12)
def cached_scores(model: Model, source_token: str, _frame: pd.DataFrame, fields: Fields) -> np.ndarray:
    return score(model, _frame, fields)


def score_dataset(model: Model, dataset: Dataset) -> np.ndarray:
    return cached_scores(model, dataset.token, dataset.frame, dataset.fields)
