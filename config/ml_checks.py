from dataclasses import dataclass

LABELS = {"legitimate": 0, "fraud": 1}
SOURCE_LABEL_COLUMNS = {
    "ulb": "Class",
    "sparkov": "is_fraud",
    "ieee-cis": "isFraud",
    "s6e11": "is_fraud",
    "cardhistory-fraud": "is_fraud",
    "financial-transactions": "is_fraud",  # Sau khi nối nhãn JSON theo mã giao dịch.
    "tabformer": "Is Fraud?",
    "fraud-detection-handbook": "TX_FRAUD",
}
TEXT_LABEL_DATASETS = {"financial-transactions", "tabformer"}

# Baseline tạm theo PR #12. Chốt đơn vị và chính sách tiền tệ trước khi gộp train.
SHARED_FEATURES = ["amount"]
# Chỉ định snapshot đã chuẩn hóa và đồng hồ được duyệt cho từng dataset được chọn.
PROJECT_INPUTS: dict[str, str] = {}
SOURCE_TIMESTAMPS: dict[str, str] = {}
# Độ trễ nhãn đã được nhóm duyệt, tính bằng giây trên cùng đồng hồ dữ liệu.
PROJECT_LABEL_DELAY_SECONDS: dict[str, int] = {}
UNKNOWN_LABEL_POLICY: str | None = None


@dataclass(frozen=True)
class QualityPolicy:
    ml_gate_threshold: float
    network_threshold: float
    alert_budget: int
    min_average_precision: float
    min_recall_at_k: float
    min_precision_at_k: float
    min_fraud_amount_recall_at_k: float
    min_fraud_cases: int

    @property
    def metric_floors(self) -> dict[str, float]:
        return {
            "average_precision": self.min_average_precision,
            "recall_at_k": self.min_recall_at_k,
            "precision_at_k": self.min_precision_at_k,
            "fraud_amount_recall_at_k": self.min_fraud_amount_recall_at_k,
        }


DEMO_FEATURES = ["amount"]
# Each tuple holds the train cutoff, validation cutoff, and evaluation as-of time.
DEMO_WINDOWS = {name: (600, 800, 1000) for name in ("ulb", "sparkov", "ieee-cis")}
DEMO_POLICY = QualityPolicy(
    ml_gate_threshold=0.20,
    network_threshold=0.50,
    alert_budget=25,
    min_average_precision=0.80,
    min_recall_at_k=0.80,
    min_precision_at_k=0.50,
    min_fraud_amount_recall_at_k=0.80,
    min_fraud_cases=10,
)

PROJECT_WINDOWS: dict[str, tuple[int, int, int]] = {}
# KAN-34 chốt tên metric. Điền cận dưới đã được duyệt trước khi release dữ liệu thật.
PROJECT_POLICY: QualityPolicy | None = None
