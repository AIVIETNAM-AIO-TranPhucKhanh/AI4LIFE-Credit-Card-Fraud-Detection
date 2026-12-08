"""Build and execute the five aggregate-only research notebooks and export figures."""

import os
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

from research.optimization.common import ROOT

START = """import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

repo = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'config/optimization-r1.json').exists())
root = repo / os.environ.get('AI4LIFE_RESEARCH_RUN', 'experiments/optimization-r1')


def table(name):
    return pd.read_csv(root / 'tables' / (name + '.csv'))


def trace(name):
    return json.loads((root / name).read_text())


def figure(name):
    plt.tight_layout()
    plt.savefig(root / 'figures' / (name + '.png'), dpi=155, bbox_inches='tight')
    plt.show()
"""

BOOKS = [
    (
        "09_optimization_imbalance",
        "Khi nào LightGBM mất khả năng xếp hạng trên ULB?",
        "Hai cửa sổ forward dùng cùng cohort tự nhiên. Mỗi ablation thay một hoặc một tổ hợp giả định có ghi trong cấu hình. Kiểm tra score saturation, thực nghiệm loss và chi phí fit.",
        """trials = table('ablations')
g = trials.query("profile == 'ulb' and model == 'lightgbm'")
assert g.groupby('variant').size().eq(2).all()
display(g.groupby('variant')[['AP','objective','saturated','elapsed']].mean().round(4))
display(pd.DataFrame(trace('imbalance.json')))
ax = g.pivot(index='variant', columns='fit_fraction', values='AP').plot.barh(figsize=(8,5))
ax.set(xlabel='Average Precision', ylabel='Biến thể')
figure('ulb-lightgbm')""",
        "Điểm bão hòa giảm mạnh khi undersample genuine ở bước fit. Weighted BCE cải thiện Recall@K nhưng log loss tăng. Hai cửa sổ có ít fraud và dùng chung một nguồn. Hiệu ứng nhiều yếu tố không xác định duy nhất một nguyên nhân.",
    ),
    (
        "10_calibration_policy",
        "Một ngưỡng chọn cho ngân sách 0,5% tạo ra bao nhiêu cảnh báo?",
        "Đo calibration trên outer đã xem, dùng mười bin độ rộng 0,1. Tách việc fit Platt/isotonic và chọn ngưỡng thành hai đoạn thời gian. Reliability diagram dùng các bin có quan sát.",
        """cal = table('calibration')
pol = table('policies')
selected = pol.query("profile == 'ulb' and model == 'random_forest' and method == 'platt'")
assert len(selected) == 5 and (selected.tp + selected.fp + selected.fn + selected.tn).nunique() == 1
display(selected[['budget','threshold','tp','fp','rate','amount_captured','hypothetical_cost']])
display(cal.query("profile == 'ulb' and model == 'random_forest'")[['method','brier','logloss','ece']])
bins = table('reliability').query("profile == 'ulb' and model == 'random_forest'")
fig, axes = plt.subplots(1,2,figsize=(10,4))
for name, frame in bins.groupby('method'):
    axes[0].plot(frame.prediction, frame.observed, 'o-', label=name)
axes[0].plot([0,1],[0,1],'k:')
axes[0].set(xlabel='Điểm dự báo trung bình', ylabel='Tỷ lệ fraud quan sát')
axes[0].legend()
axes[1].plot(selected.budget*100, selected.hypothetical_cost, 'o-')
axes[1].set(xlabel='Ngân sách mục tiêu (%)', ylabel='Chi phí giả định (đơn vị nguồn)')
figure('calibration-policy')""",
        "Ở ULB, RF vượt ngân sách mục tiêu trên outer. Mỗi bin có số fraud khác nhau. Đường nối chỉ hỗ trợ đọc biểu đồ. Chi phí dùng 5 đơn vị mỗi review cộng số tiền fraud bỏ sót, chưa có chi phí nghiệp vụ xác nhận.",
    ),
    (
        "11_hybrid_robustness",
        "Điểm bất thường bổ sung được gì cho mô hình supervised?",
        "Giữ trọng số fusion cố định 90/10. So với từng thành phần trên cùng dữ liệu, kiểm tra subgroup theo thời gian và stress mất feature. SHAP của CatBoost được tính từ 4.096 hàng development mỗi profile.",
        """board = table('leaderboard').query("track == 'development'")
ap = board.pivot(index='profile', columns='model', values='average_precision')
delta = pd.DataFrame({name:ap[name]-ap[name.split('+')[0]] for name in ap if '+' in name})
assert delta.shape == (4,3)
display(delta.round(4))
for p in ap.index:
    s = trace('stress/'+p+'.json')
    print(p, max(s['catboost_mean_abs_shap'], key=s['catboost_mean_abs_shap'].get),
          round(s['original_ap'],4), round(s['stress_ap'],4), s['stress_alert_changes'])
time = table('subgroups').query("model == 'catboost' and group.str.startswith('time_')",engine='python')
ax = time.pivot(index='group',columns='profile',values='ap').plot(marker='o')
ax.set(xlabel='Tứ phân vị thời gian của outer', ylabel='Average Precision')
figure('temporal-robustness')""",
        "Độ nhạy lớn với mất feature ở IEEE-CIS và Sparkov cho thấy cần giám sát schema và giá trị lạ. Chênh lệch AP của fusion phụ thuộc cả cách đổi score sang percentile. Các phân tích stress và attribution chỉ mang tính hồi cứu.",
    ),
    (
        "12_sequence_comparison",
        "Mạng tuần tự có tận dụng lịch sử thẻ tốt hơn cây không?",
        "Giữ nguyên quần thể Sparkov và so cùng tám sự kiện khả dụng. Cây nhận trung bình vector quá khứ và số lượng. Mục tiêu có nhánh đặc trưng hiện tại riêng. Kiểm lại điều kiện timestamp với kết quả oracle độc lập.",
        """seq = trace('sequence/summary.json')
assert seq['all_predecessors_verified'] and seq['independent_first_clock_match']
assert seq['cold_rows'] == seq['cold_fraud'] == seq['cold_distinct_cards'] == 16
rows=table('leaderboard').query("track == 'sequence'").set_index('model')
assert rows.rows.nunique() == rows.fraud_cases.nunique() == 1
display(rows[['average_precision','roc_auc','recall@0.005','precision@0.005','fp']].round(4))
ax=rows.average_precision.sort_values().plot.barh()
ax.set(xlabel='Average Precision',ylabel='Mô hình và ngữ cảnh')
figure('sequence-comparison')""",
        "GRU phụ thuộc rõ vào history. LSTM tám bước kém GRU trên cohort này. Cả hai thấp hơn CatBoost nhận cùng ngữ cảnh. 16 giao dịch đầu của thẻ đều dương tính, nên không ước lượng được FPR trên nhóm đó.",
    ),
    (
        "13_development_benchmark",
        "Ứng viên nào phù hợp với từng profile và năng lực review?",
        "Tổng hợp kết quả outer, so theo cohort và phiên bản fit. Đánh giá throughput và footprint của các bundle đã chạy. Các điểm frozen dùng protocol cũ.",
        """board = table('leaderboard')
main=board.query("track == 'development' and model in ['random_forest','xgboost','lightgbm','mlp','autoencoder','catboost']")
ap=main.pivot(index='profile',columns='model',values='average_precision')
assert ap.notna().sum().sum()==24
display(ap.round(4))
display(table('resources').groupby('model')[['fit_seconds','estimator_bytes','peak_worker_mib']].median().round(2))
display(table('latency').query("path == 'loopback_single'")[['profile','p50','p95','p99']].round(2))
ax=ap.T.plot.bar(figsize=(9,4))
ax.set(xlabel='Họ mô hình',ylabel='Average Precision')
figure('profile-benchmark')""",
        "Đánh đổi phụ thuộc thông tin history, số fraud và chi phí review. Các số đo latency lấy trên máy local. Bảng riêng cho frozen, refit với cùng cấu hình và development giúp đọc đúng ảnh hưởng của thời điểm kết thúc train.",
    ),
]


def run():
    path = Path(os.environ.get("AI4LIFE_RESEARCH_NOTEBOOKS", "research/notebooks"))
    path.mkdir(parents=True, exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=False)
    for name, title, method, code, interpretation in BOOKS:
        target = path / (name + ".ipynb")
        if target.exists():
            raise FileExistsError(target)
        doc = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("# " + title + "\n\n" + method),
                nb.v4.new_code_cell(START),
                nb.v4.new_code_cell(code),
                nb.v4.new_markdown_cell(
                    "### Diễn giải và giới hạn\n\n" + interpretation
                ),
            ]
        )
        NotebookClient(
            doc,
            kernel_name="python3",
            timeout=120,
            resources={"metadata": {"path": str(Path.cwd())}},
        ).execute()
        assert all(
            c.execution_count is not None for c in doc.cells if c.cell_type == "code"
        )
        nb.write(doc, target)


if __name__ == "__main__":
    run()
