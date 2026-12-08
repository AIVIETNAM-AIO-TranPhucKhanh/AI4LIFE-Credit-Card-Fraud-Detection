"""Render the human report and scenario cards from the sealed aggregate traces."""

import json

import pandas as pd

from research.optimization.common import ROOT

CANDIDATES = {
    "ulb": "random_forest",
    "sparkov-cold": "mlp",
    "sparkov-history": "xgboost",
    "ieee-cis": "catboost",
}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def table(df):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x)

    return "\n".join(
        [
            "| " + " | ".join(df.columns) + " |",
            "|" + "---|" * len(df.columns),
            *[
                "| " + " | ".join(map(fmt, values)) + " |"
                for values in df.itertuples(index=False, name=None)
            ],
        ]
    )


def exclusive(path, body):
    with path.open("x", encoding="utf-8") as f:
        f.write(body.rstrip() + "\n")


def run():
    def csv(name):
        return pd.read_csv(ROOT / "tables" / (name + ".csv"))

    board = csv("leaderboard")
    pol = csv("policies")
    cal = csv("calibration")
    trial = csv("ablations")
    grid = csv("forward-grid")
    resources = csv("resources")
    lat = csv("latency")
    main = board[board.track == "development"]
    source = []
    chosen = []
    calibr = []
    capacity = []
    robust = []
    control = []
    folders = ROOT / "model-cards"
    folders.mkdir(exist_ok=False)
    scope = {
        "ulb": "Giao dịch PCA ẩn danh, không có thẻ; ưu tiên shortlist và kiểm soát số review.",
        "sparkov-cold": "Giao dịch Sparkov không yêu cầu lịch sử khi serve, kể cả khi thẻ có trong train.",
        "sparkov-history": "Có state đúng thẻ, đúng thứ tự hoặc replay lịch sử khả dụng trước target.",
        "ieee-cis": "Transaction-only, schema 62 feature; cần giám sát missing indicator và categorical drift.",
    }
    caveat = {
        "ulb": "Outer có 57 fraud. Tỷ lệ alert vượt 0,5% và RF thua CatBoost frozen về AP.",
        "sparkov-cold": "AP thay đổi giữa các mùa. Cohort cold-profile gồm mọi giao dịch; chỉ 16 giao dịch trong outer thực sự là lần đầu xuất hiện của thẻ.",
        "sparkov-history": "Thiếu state làm thay đổi hợp đồng. History ở thử nghiệm đã warm từ train; cần đo phục hồi state khi triển khai.",
        "ieee-cis": "Ngưỡng này bỏ sót phần lớn fraud. CatBoost frozen có AP cao hơn, cần cohort mới để phân xử.",
    }
    for p, n in CANDIDATES.items():
        manifest = read(f"decisions/{p}/manifest.json")
        source.append(
            [
                p,
                manifest["train_rows"],
                manifest["validation_rows"],
                manifest["validation_fraud"],
                str(manifest["validation_start_time"]),
                manifest["probability_rows"],
                manifest["policy_rows"],
            ]
        )
        rank = main.query("profile==@p and model==@n").iloc[0]
        fixed = pol.query(
            "profile==@p and model==@n and method=='platt' and budget==0.005"
        ).iloc[0]
        chosen.append(
            [
                p,
                n,
                rank.average_precision,
                rank["recall@0.005"],
                rank["precision@0.005"],
                fixed.tp,
                fixed.fp,
                fixed.fn,
                100 * fixed.rate,
            ]
        )
        c = cal.query("profile==@p and model==@n")
        calibr.extend(
            [[p, x.method, x.brier, x.logloss, x.ece] for x in c.itertuples()]
        )
        s = read(f"stress/{p}.json")
        high = max(s["catboost_mean_abs_shap"], key=s["catboost_mean_abs_shap"].get)
        robust.append(
            [
                p,
                high,
                s["original_ap"],
                s["stress_ap"],
                s["stress_alert_changes"],
                s["mlp_alert_disagreements"],
                s["ap_delay_subset"],
            ]
        )
        ctl = read(f"controls/{p}/catboost.json")
        control.append(
            [
                p,
                ctl["parent_frozen_ap"],
                ctl["average_precision"],
                main.query("profile==@p and model=='catboost'")
                .iloc[0]
                .average_precision,
            ]
        )
        cpu = resources.query("profile==@p and model==@n").iloc[0]
        net = lat.query("profile==@p and path=='loopback_single'").iloc[0]
        batch = read("transport.json")[manifest["feature_profile"]]
        capacity.append(
            [
                p,
                round(cpu.fit_seconds, 2),
                round(cpu.peak_worker_mib),
                round(cpu.estimator_bytes / 1024),
                round(net.p50, 2),
                round(net.p95, 2),
                round(net.p99, 2),
                round(batch["rows_per_second"]),
            ]
        )
        selected = pol.query("profile==@p and model==@n and method=='platt'")[
            ["budget", "fp", "tp", "recall", "amount_captured", "hypothetical_cost"]
        ]
        meta = next(
            m
            for m in read("holdout-candidates.json")["candidates"]
            if m["feature_profile"] == manifest["feature_profile"]
        )
        card = f"""# {p} · {n}

{scope[p]} Phiên bản `{meta["model_version"]}`, parent `{meta["parent_version"]}`.

Fit trên 85% đầu của train, transformers trong fit, Platt trên 7,5% kế tiếp, ngưỡng tại 7,5% cuối. Outer gồm {int(rank.rows):,} giao dịch, {int(rank.fraud_cases):,} fraud. AP raw {rank.average_precision:.4f}, ROC AUC {rank.roc_auc:.4f}. Top 1% bắt {rank["recall@0.01"]:.2%} số fraud và {rank["fraud_amount_recall@0.01"]:.2%} giá trị fraud. Điểm đưa qua endpoint là ước lượng xác suất hồi cứu. Ngưỡng cố định {meta["threshold"]:.10g}. Decision dùng ≥.

{table(selected)}

Chi phí mô phỏng gồm 5 đơn vị cho mỗi review và giá trị fraud còn sót. Ngân sách chỉ ràng buộc trên đoạn policy selection. {caveat[p]}

HTTP loopback P50/P95/P99 {net.p50:.2f}/{net.p95:.2f}/{net.p99:.2f} ms. Fit base {cpu.fit_seconds:.2f} s, peak worker {cpu.peak_worker_mib:.0f} MiB. Base artifact {int(cpu.estimator_bytes):,} bytes. Checksum bundle hiệu chỉnh `{meta["artifact_sha256"]}`. Cohort nguồn và thời gian trong [manifest](../decisions/{p}/manifest.json). Chi tiết metrics, subgroup, calibration bins và score quantiles trong [kết quả](../decisions/{p}/{n}.json).

Dùng để chạy nghiên cứu và kiểm tích hợp local. Quyền release, SLA và kết quả trên cohort độc lập đang chờ xác nhận.
"""
        exclusive(folders / (p + ".md"), card)
    seq = board.query("track=='sequence'")[
        ["model", "average_precision", "roc_auc", "recall@0.005", "precision@0.005"]
    ]
    pivot = (
        main.pivot(index="model", columns="profile", values="average_precision")
        .reindex(columns=CANDIDATES)
        .reset_index()
    )
    lgb = (
        trial.query("profile=='ulb' and model=='lightgbm'")
        .groupby("variant")[["AP", "saturated", "objective"]]
        .mean()
        .reset_index()
    )
    scores = grid.groupby(
        ["profile", "model", "option"], as_index=False
    ).objective.mean()
    grid_best = (
        scores.loc[scores.groupby(["profile", "model"]).objective.idxmax()]
        .pivot(index="model", columns="profile", values="objective")
        .reset_index()
    )
    report = f"""# AI4LIFE · Báo cáo nghiên cứu development

**v0.2.0-research.1** · Local · Baseline `a31951fb6e52e0d8b7cb5503fc3c50342c616034`

## 1. Kết quả chính

Trên cùng 56.402 giao dịch ULB, RF đạt AP 0,7643, LightGBM sau tuning 0,7588 và CatBoost frozen 0,7900. Trên Sparkov, MLP dùng giao dịch hiện tại đạt 0,8591; khi có history, XGBoost đạt 0,9699. Trên IEEE-CIS, CatBoost nghiên cứu đạt 0,5260 so với frozen 0,5821. Việc chọn model cho vận hành còn phụ thuộc số cảnh báo ở ngưỡng cố định. Mọi số dưới đây là development hồi cứu.

## 2. Câu hỏi nghiên cứu

Có tái hiện được bất thường LightGBM và ưu thế MLP không? Anomaly/sequence bổ sung thông tin khi nào? Calibration có chuyển tốt sang giai đoạn sau không? Cùng một policy có cho cùng quyết định từ mọi giao diện không?

## 3. Nguồn, cohort và ranh giới

{table(pd.DataFrame(source, columns=["Profile", "Train cũ", "Outer", "Fraud outer", "Bắt đầu outer", "Fit calibrator", "Chọn ngưỡng"]))}

ULB giữ PCA và Amount, bỏ 561 exact train predictor matches khỏi outer. Sparkov dùng official training file và ba tháng cuối làm validation, cả hai profile có cùng giao dịch. IEEE-CIS chỉ dùng transaction table đã pin. SHA và label semantics nằm trong manifest mỗi profile dưới [decisions](decisions/). Mã định danh chỉ phục vụ split, kiểm history và tie-break theo hợp đồng.

## 4. Thiết kế đánh giá

Hai cửa sổ expanding trên train cũ dùng [0%,50%) → [50%,65%) và [0%,70%) → [70%,85%). Cut chuyển về đầu nhóm cùng timestamp. ULB loại bản ghi tuning trùng predictor với fit. Mô hình tabular cuối dùng 85% train, Platt/isotonic fit 85–92,5%, ngưỡng chọn 92,5–100%, outer cũ chỉ dùng để mô tả kết quả. 32 estimator đã được fit theo đúng mốc 85% ở đợt trước được load và đối chiếu score digest; lựa chọn config lịch sử của chúng dùng AP ở một cửa sổ. Grid hai cửa sổ là thí nghiệm riêng. Ngưỡng được chốt trước khi đánh giá outer, trong khi Top-K sắp hạng toàn outer với tie-break bằng ID. Nhãn quan sát hồi cứu không ghi thời điểm xác nhận. Trên ULB, có 2/12.816 hàng calibration và 33/12.817 hàng policy trùng predictor với prefix trước đó, đều genuine. Đoạn policy có đúng 4 fraud; ngưỡng dùng phân phối score và outer giữ nguyên chính sách quarantine. [Kiểm overlap](audit/ulb-calibration-overlap.json)

## 5. Feature và thông tin khả dụng

Numeric scale/clip và vocabulary chỉ học từ fit (riêng AE từ genuine). One-hot chặn cardinality ở 32 mức và tần suất tối thiểu 64 cho adapter bounded; unknown theo bucket hiếm khi khả dụng. IEEE giữ missing flags. AE giữ CSR và chỉ densify từng batch. CatBoost dùng native category. History Sparkov cập nhật sau toàn bộ nhóm cùng clock. ULB không có định danh thẻ.

## 6. Mô hình

Dummy prior đo prevalence; logistic tuyến tính có scale và class weights; RF bagging; XGBoost/LightGBM boosting histogram; CatBoost native categorical. MLP supervised dùng weighted mini-batch; AE bottleneck tối ưu reconstruction; IF xếp theo isolation path. GRU/LSTM dùng trạng thái có mask cùng nhánh giao dịch hiện tại. Kiến trúc và cấu hình chi tiết ở [config family](../../config/finalization.json) và [mã nghiên cứu](../../research/optimization/).

## 7. Tuning và compute

Grid hữu hạn tránh chọn linh hoạt sau khi xem outer. {len(grid)} lượt gồm hai option cho tám họ cùng dummy tại hai origin trên bốn profile; mỗi origin dùng đúng cùng subset ngẫu nhiên tối đa 80.000 dòng, seed 42. AE/IF lọc genuine khi fit theo thiết kế. {len(trial)} lượt ablation bổ sung trên toàn prefix. Objective 0,7 AP + 0,3 Recall@0,5%. Chỉ refit thêm LightGBM ULB theo objective hai cửa sổ. Bảng là **objective trung bình tốt nhất trong grid inner**, không phải AP outer.

{table(grid_best)}

Dài nhất trong supplementary grid {grid.seconds.max():.2f} s, giới hạn kế hoạch 360 s/trial và 1.800 s/profile-stage. Worker benchmark gốc có hard timeout; lượt grid bổ sung đo elapsed trong tiến trình, không cưỡng chế timeout từng fit. Chọn CPU bốn thread trên M5 Pro, 24 GiB, có MPS; chưa đo độc lập trên MPS. [Mọi lượt grid](tables/forward-grid.csv) · [126 ablation](tables/ablations.csv) · [Hardware và phiên bản](audit/environment.json)

## 8. Leaderboard outer

{table(pivot)}

Bảng [leaderboard đầy đủ](tables/leaderboard.csv) có AP, ROC AUC, TP/FP/FN/TN, FPR, Precision/Recall/Amount Recall@0,5% và 1% cho cả frozen, matched refit và chuỗi. Đối chứng CatBoost tách ảnh hưởng của cấu hình và mốc kết thúc fit:

{table(pd.DataFrame(control, columns=["Profile", "Frozen fit toàn train", "Cấu hình frozen fit 85%", "Config nghiên cứu fit 85%"]))}

Hai cột fit 85% cùng cohort. Chênh lệch giữa frozen và research có thể bao gồm hiệu ứng lượng dữ liệu fit. Frozen v0.1.1 chọn ngưỡng trên validation lịch sử, nên so workload với policy mới phải ghi rõ provenance.

## 9. Calibration

{table(pd.DataFrame(calibr, columns=["Profile", "Phương pháp", "Brier", "Log loss", "ECE"]))}

ECE là trung bình có trọng số số hàng của chênh lệch tuyệt đối prediction–prevalence trong 10 bin đều trên [0,1], điểm 1 vào bin cuối. Brier và log loss của identity anomaly/fusion trong file chi tiết chỉ mô tả thang điểm giả định. Platt được fit riêng có nhãn. Isotonic có thể tạo ties và đổi AP. ECE nhỏ trên dữ liệu hiếm cần đọc cùng số dòng/fraud mỗi bin. [Reliability diagram](figures/calibration-policy.png) · [Các bin](tables/reliability.csv)

## 10. Mất cân bằng và LightGBM

{table(lgb)}

Đã kiểm cùng feature ULB, cùng cutoff, cùng cohort và chiều score. Cửa sổ thứ hai cho AP 0,2878 với 96,59% score sát 0/1; đảo score cho AP gần prevalence. Undersample 25% genuine trong fit (giữ mọi fraud) cho AP 0,8474 và 0% bão hòa. Fresh fits tái hiện hai kết quả. Adapter bảo toàn từng giá trị/column và cho đúng cùng score với estimator trực tiếp. Với reference, tỷ lệ bão hòa tăng từ 0,62% ở 10 vòng lên 96,59% ở 240 vòng; undersampling giữ tỷ lệ này ở 0% trên cả năm checkpoint. [Learning curve](audit/lgb-curve.json). Giảm learning rate, thêm L2 hoặc thay weighting cũng cải thiện mạnh; giảm bins hay chỉ tăng min leaf không khắc phục tương đương. Dữ liệu cho thấy tương tác weighting/regularization và boosting trên lớp hiếm, chưa xác lập một nguyên nhân duy nhất. AP outer của bản đã chọn tăng từ 0,1350 lên 0,7588. [Đồ thị](figures/ulb-lightgbm.png) · [Tái lập](audit/repro.json)

{table(pd.DataFrame(read("imbalance.json")))}

Thử BCE trên cùng MLP ULB và cùng seed. Weighted BCE tăng ranking/recall, log loss xấu hơn. Focal tại γ=2 mất lợi ích recall; chi phí calibration cao hơn. Oversample sao chép positives và undersample chỉ thực hiện trong fit của LightGBM. SMOTE chưa chạy vì không có giả định đã kiểm chứng về giao dịch hợp lệ khi nội suy, đặc biệt cho category/history.

## 11. Anomaly detection

ULB outer có AP 0,4366 cho AE và 0,0301 cho IF. Trong mẫu decomposition, tổng residual numeric trung bình genuine 8,33 và fraud 155,67. Trên IEEE, residual categorical genuine 4,04 và fraud 3,88; numeric 1,11 và 1,93. Chênh lệch này phù hợp với việc reconstructed rarity ít đặc hiệu cho fraud IEEE. Trên ULB, AE wide cho AP inner trung bình 0,547 so với 0,362 ở reference; cho dữ liệu mixed vào fit giảm xuống 0,088. Các phép thử IF thay cây, subsample, feature fraction, bỏ amount, seed và mixed reference đều có kết quả riêng. Đổi tỷ lệ contamination dùng làm offset không tạo bằng chứng cải thiện ranking.

AUC đo xác suất sắp đúng một cặp fraud–genuine; với prevalence ULB gần 0,1%, chỉ một phần rất nhỏ genuine có score cao đã chiếm phần lớn ngân sách review. Vì vậy phải đọc Precision@K và FP cùng AUC. Ở thí nghiệm early stopping ULB/IEEE, validation reconstruction vẫn giảm đến epoch 8, cùng epoch mà fixed training dừng. Đổi trọng số nhóm trên IEEE tăng AP inner 0,0348 → 0,0376. [Loss curves](ae-stopping/) · [Phân rã và quantiles theo nhãn](decisions/)

## 12. Hybrid

Cộng percentile theo empirical CDF fit từ calibration reference, trọng số supervised/anomaly 90/10 cố định. Trên ULB, MLP+AE cải thiện khoảng 0,038 AP so với MLP, CatBoost+AE tăng khoảng 0,004. Cả ba hybrid giảm AP trên cold, history và IEEE. Chưa đủ cơ sở đóng gói hybrid thành policy mặc định. Không train meta-model trên prediction in-sample. [Các thành phần và hybrid](tables/leaderboard.csv)

## 13. Chuỗi và cold start

{table(seq)}

Đã đối chiếu mọi predecessor ở cả tám vị trí với clock và thẻ trên 1.296.675 giao dịch Sparkov. Cách tính độc lập dùng timestamp đầu tiên theo thẻ khớp hoàn toàn mask không history. Outer có 16 dòng đầu tiên của 16 thẻ và cả 16 là fraud. Đây là thuộc tính của source/cutoff hiện tại; không có negative để ước lượng FPR ở nhóm này hoặc chứng minh cơ chế sinh dữ liệu. GRU8 bỏ context chỉ còn AP 0,2934. CatBoost và XGBoost dùng mean tám vector trước đó cùng count và feature hiện tại vượt cả GRU/LSTM. [So sánh chuỗi](figures/sequence-comparison.png) · [Kết quả và kiểm định lịch sử](sequence/summary.json)

## 14. Explainability

TreeSHAP native CatBoost trên tối đa 4.096 dòng/profile, hệ số logistic sau biến đổi, lỗi tái tạo theo nhóm và mask từng độ dài context. Grouped permutation AP của benchmark trước được giữ kèm index. Mỗi phép giải thích dùng development. SHAP cao thể hiện đóng góp cho score của model, không xác định nguyên nhân fraud. [Stress và SHAP](stress/) · [Permutation baseline](../finalization/verification/)

## 15. Sai số và disagreement

{table(pd.DataFrame(robust, columns=["Profile", "Top |SHAP|".replace("|", ""), "AP gốc", "AP stress", "Quyết định đổi", "CB/MLP bất đồng", "AP sau delay giả định"]))}

Với ULB CatBoost, 292 FP và 10 FN theo policy raw; median amount của FN là 65,49, p95 là 1.494,67. Workload và value loss có thể biến động mạnh với ít giao dịch giá trị cao. Mỗi trace lưu score quantile theo lớp, score/amount tails FP và FN; [bảng subgroup](tables/subgroups.csv) gồm high amount theo p95 trên fit và bốn đoạn thời gian. Chưa đủ nhãn loại fraud để gán cơ chế cho các lỗi hiếm.

## 16. Robustness và drift

Stress thay V14 bằng median fit, category Sparkov bằng một mức chưa thấy, hoặc C1 IEEE bằng missing/flag. Thử xóa trường bắt buộc ở raw được từ chối trên cả bốn profile. Delay giả định cắt 1 giờ (ULB) hoặc 24 giờ cuối (Sparkov/IEEE) để đo subset có thể đã mature. Không có timestamp xác nhận thật để đánh giá delayed feedback hoặc online learning. Đề xuất theo dõi missing/unknown, decile amount, score và alert rate theo ngày/profile. Khi nhãn đã mature, so AP, policy recall và workload theo cửa sổ với baseline đã khóa. Drift kéo dài qua hai cửa sổ là tín hiệu mở điều tra; retrain cần replay và phê duyệt riêng. [Temporal AP](figures/temporal-robustness.png)

## 17. Thời gian và tài nguyên

{table(pd.DataFrame(capacity, columns=["Profile", "Fit base s", "Peak MiB", "Base KiB", "HTTP P50 ms", "P95", "P99", "HTTP batch rows/s"]))}

Serving local, 101 request đơn warm, batch/replay 256 dòng synthetic, 31 lần sau warm-up. Fit time/RSS ở bảng lấy từ fit worker của chính base đã reload. Log mới lưu elapsed từng trial; chưa có peak process độc lập cho mọi ablation. [Feature, estimator, full path](tables/latency.csv) · [Batch HTTP](transport.json) · [32 footprint và fit](tables/resources.csv)

## 18. Kiến trúc engineering

Data loader kiểm pinned SHA và ranh giới → FeatureSession theo profile → adapter/pipeline train-only → score semantics → Platt → ngưỡng versioned. Registry khớp schema và checksum khi load. Joblib chứa base preprocessing và calibrator. Chỉ dùng release-registry để handoff; registry trung gian được giữ để truy vết. LSTM có masked h/c, test score_request sau reload cùng history. [Bản triển khai](../../research/optimization/) · [Metadata đã khóa](holdout-candidates.json)

## 19. API và readiness

FastAPI loopback, CLI subprocess và Streamlit AppTest khớp quyết định ở bốn profile; exercise batch độc lập hoặc CSV replay theo contract. Latency local chưa xác lập SLA nhiều client hay failover. GRU/LSTM vẫn dùng adapter riêng. Chưa có dispatch hoặc production endpoint. [Bằng chứng](serving.json) · [Hợp đồng tích hợp](../../research/optimization/INTEGRATION.md)

## 20. Tái lập và kiểm chứng

Kiểm 244 SHA lịch sử và 145 SHA ở checkout gốc, sáu notebook 03–08 lưu đủ execution count; replay score SHA của 32 bundle, chạy lại toàn bộ 17 frozen bundle và khớp report đã lưu. Các notebook mới đọc aggregate đã ghi và chạy lại các bảng/đồ thị với assertions. Fresh fit tái hiện trường hợp LightGBM mạnh/yếu trong dung sai 1e-12. CPU deterministic và seed được ghi. [Audit](../../research/optimization/AUDIT.md) · [Lệnh chạy lại](../../research/optimization/README.md) · [Evidence index](EVIDENCE_INDEX.json)

## 21. Giới hạn suy luận

Outer đã được xem nhiều lần; chọn ứng viên dựa trên đó chỉ tạo giả thuyết cho lần đánh giá độc lập. Hai window inner chồng prefix, ba seed chỉ áp dụng một phần. Bootstrap Sparkov cold dùng 200 resample cặp, block 4.096 dòng, seed 42. ΔAP MLP so với CatBoost frozen +0,0176. [Moving-block đúng protocol](decisions/sparkov-cold/moving-bootstrap.json) cho khoảng percentile 95% [0,0099; 0,0262]; [sensitivity với phân vùng không chồng lấp](decisions/sparkov-cold/paired-bootstrap.json) cho [0,0106; 0,0260]. Ba seed trên window sớm cho AP 0,8525–0,8554 và window muộn 0,7987–0,8152. Các khoảng bootstrap có điều kiện trên mô hình, cohort và block hiện tại. Chưa bao gồm bất định tái huấn luyện, đa so sánh hoặc dịch chuyển sang nguồn khác.

## 22. Model card và chính sách theo tình huống

{table(pd.DataFrame(chosen, columns=["Profile", "Ứng viên", "AP", "R@0,5%", "P@0,5%", "TP policy", "FP", "FN", "Alert thực %"]))}

RF ULB là ứng viên khi ưu tiên ranking với tabular gọn, nhưng 382 FP và tỷ lệ alert 0,76% cần đối chiếu công suất đội review. MLP cold nhỏ và có tín hiệu cải thiện qua các seed; mức AP thay đổi giữa hai thời kỳ. Với history khả dụng, ưu tiên XGBoost cho replay; chuyển mode cold phải chọn version rõ ràng. Với IEEE, CatBoost chỉ bắt 240/3.042 fraud ở policy này, cần xác nhận mục tiêu recall hoặc điều chỉnh ngân sách trên development mới. Các policy có cùng ngân sách danh nghĩa 0,5%, Platt và ngưỡng chốt trên đoạn policy. [Bốn model card](model-cards/) · [735 policy/cost rows](tables/policies.csv)

## 23. Việc còn chặn

Review #12/#13 cần xử lý catalog và two-gate/CI. #14 cần plot smoke và dependency; #15 draft. Linux hosted CI, kiểm thử tải đồng thời, xác nhận label maturity, quyền dữ liệu mới và phê duyệt holdout/production còn mở. CardHistory-Fraud cần provenance/license, fingerprint và audit reissue/episode, clock và cột sinh kịch bản. S6E11 thiếu giao thức thời gian/entity đã phê duyệt. Hai nguồn chưa đủ điều kiện đưa vào benchmark.

## 24. Hướng nghiên cứu kế tiếp

Ưu tiên cohort độc lập và đo cost từ nghiệp vụ. Nếu cần nghiên cứu history dài, khóa trước câu hỏi và compute trên Sparkov rồi so lại với tabular matched-context. Transformer, ExtraTrees, SMOTE và supervised stack không được chạy trong phạm vi này. Không khai triển thêm family từ cùng outer để tìm điểm cao hơn. Các kết quả kém, warning hội tụ và trial đều được lưu.

## 25. Quy trình holdout cuối

Custodian cần cung cấp snapshot mới và SHA, ngày bắt đầu/kết thúc, label-maturity và quyền. Bốn candidate bundle có hash cụ thể, calibrator và threshold đã khóa. Protocol quy định người duyệt, tiêu chí non-inferiority đề xuất, workload, bootstrap, một lần thực hiện và cách xử lý thất bại. Trạng thái hiện tại **PENDING**, chưa mở cohort. [Giao thức chi tiết](../../research/optimization/HOLDOUT.md)
"""
    exclusive(ROOT / "FINAL_REPORT.md", report)


if __name__ == "__main__":
    run()
