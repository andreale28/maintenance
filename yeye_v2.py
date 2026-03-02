import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import (
    concordance_index_censored,
    integrated_brier_score,
    brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.functions import StepFunction
from sklearn.model_selection import GridSearchCV, RepeatedKFold, train_test_split

# [P1-2] Định nghĩa rõ ràng các trạng thái hợp lệ
KNOWN_FAILURE = {"MAINTENANCE_START", "MAINTENANCE_PROGRESS"}
KNOWN_STATUSES = {"RUNNING"} | KNOWN_FAILURE

# [P2] Số chu kỳ tối thiểu cho 3-fold CV trên 70% train split
MIN_CYCLES = 9

FEATURE_COLUMNS = [
    "temp_mean",
    "vibe_mean",
    "temp_std",
    "vibe_std",
    "temp_max",
    "vibe_max",
    "temp_slope",
    "vibe_slope",
]


class GrinderAIOptimized:
    def __init__(self):
        # Chúng ta sẽ tìm tham số tốt nhất qua GridSearchCV
        self.best_model = None

    def load_and_preprocess(self):
        # Tự động tìm file trong thư mục
        possible_files = [
            "grinderdataver2.csv",
            "grinderdataver2.xlsx - grinderdataver2.csv.csv",
        ]
        file_path = next((f for f in possible_files if os.path.exists(f)), None)

        if not file_path:
            raise FileNotFoundError("Không tìm thấy file dữ liệu CSV trong thư mục!")

        print(f"[*] Đang xử lý dữ liệu từ: {file_path}")
        df = pd.read_csv(file_path)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df["Vibration_RMS"] = pd.to_numeric(df["Vibration_RMS"], errors="coerce")
        df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
        df = df.dropna(subset=["Vibration_RMS", "Temperature"]).sort_values("Timestamp")

        def extract_cycle_features(temp_values, vibe_values):
            temp_arr = np.asarray(temp_values, dtype=float)
            vibe_arr = np.asarray(vibe_values, dtype=float)

            def calc_slope(values):
                if len(values) < 3:
                    return 0.0
                x = np.arange(len(values), dtype=float)
                return float(np.polyfit(x, values, 1)[0])

            return {
                "temp_mean": float(np.mean(temp_arr)),
                "vibe_mean": float(np.mean(vibe_arr)),
                "temp_std": float(np.std(temp_arr, ddof=0)),
                "vibe_std": float(np.std(vibe_arr, ddof=0)),
                "temp_max": float(np.max(temp_arr)),
                "vibe_max": float(np.max(vibe_arr)),
                "temp_slope": calc_slope(temp_arr),
                "vibe_slope": calc_slope(vibe_arr),
            }

        # [P1-2] Trích xuất chu kỳ (TTF) với kiểm tra trạng thái rõ ràng
        cycles, start_t, t_list, v_list = [], None, [], []
        unknown_count = 0

        for _, row in df.iterrows():
            status = str(row["Status"]).upper().strip()

            # Bỏ qua các dòng có trạng thái không hợp lệ (ví dụ: NaN, rỗng)
            if status not in KNOWN_STATUSES:
                unknown_count += 1
                continue

            if status == "RUNNING":
                if start_t is None:
                    start_t = row["Timestamp"]
                t_list.append(row["Temperature"])
                v_list.append(row["Vibration_RMS"])
            elif status in KNOWN_FAILURE and start_t is not None:
                duration = (row["Timestamp"] - start_t).total_seconds() / 3600
                if duration > 1.0:
                    feature_values = extract_cycle_features(t_list, v_list)
                    cycles.append(
                        {
                            "time": duration,
                            "event": True,
                            **feature_values,
                        }
                    )
                start_t, t_list, v_list = None, [], []

        if unknown_count > 0:
            print(
                f"[!] Cảnh báo: Bỏ qua {unknown_count} dòng có trạng thái không hợp lệ"
            )

        # [P2] Kiểm tra số lượng chu kỳ tối thiểu
        if len(cycles) < MIN_CYCLES:
            raise ValueError(
                f"Chỉ có {len(cycles)} chu kỳ, cần ít nhất {MIN_CYCLES} "
                f"để thực hiện Cross-Validation 3-fold trên 70% dữ liệu"
            )

        data = pd.DataFrame(cycles)
        X = data[FEATURE_COLUMNS]
        y = np.empty(len(data), dtype=[("event", bool), ("time", float)])
        y["event"], y["time"] = data["event"].values, data["time"].values

        current_runtime = 0.0
        if start_t is not None:
            current_runtime = float(
                (df["Timestamp"].iloc[-1] - start_t).total_seconds() / 3600
            )

        if len(t_list) > 0 and len(v_list) > 0:
            last_feature_values = extract_cycle_features(t_list, v_list)
        else:
            last_feature_values = extract_cycle_features(
                [float(df["Temperature"].iloc[-1])],
                [float(df["Vibration_RMS"].iloc[-1])],
            )
        last_state = pd.DataFrame([last_feature_values], columns=FEATURE_COLUMNS)

        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("Feature matrix X chứa NaN hoặc Inf")
        if not np.isfinite(last_state.to_numpy(dtype=float)).all():
            raise ValueError("last_state chứa NaN hoặc Inf")
        if list(last_state.columns) != list(X.columns):
            raise ValueError("Schema last_state không khớp với X")

        print(f"[*] Trích xuất được {len(cycles)} chu kỳ hợp lệ")
        print(f"[*] Số features: {len(FEATURE_COLUMNS)} -> {FEATURE_COLUMNS}")
        for feature_name in FEATURE_COLUMNS:
            print(
                f"    - {feature_name}: "
                f"min={X[feature_name].min():.4f}, max={X[feature_name].max():.4f}"
            )
        print("[*] last_state khớp schema với X")

        return X, y, last_state, current_runtime

    def tune_and_train(self, X, y):
        # Dải tham số mở rộng — bao gồm dropout_rate để regularization
        # dropout_rate: % base learners bị loại mỗi vòng lặp (thay thế/bổ sung cho shrinkage)
        # subsample < 1.0: Stochastic Gradient Boosting — giảm overfitting
        # max_depth=2 + min_samples_leaf=5: tương tác features mà không overfitting
        param_grid = {
            "n_estimators": [50, 100, 200],  # Cân bằng giữa độ chính xác và tốc độ
            "learning_rate": [0.01, 0.05, 0.1],  # Dải rộng
            "max_depth": [1, 2],  # Stumps + cây 2 tầng (tương tác temp*vibe)
            "min_samples_leaf": [5],  # Ép mỗi lá >= 5 mẫu — chống overfitting depth=2
            "dropout_rate": [
                0.0,
                0.1,
                0.2,
            ],  # Regularization: loại bỏ % base learners mỗi vòng
            "subsample": [0.8, 1.0],  # Stochastic GB
        }

        # === GridSearchCV trên TOÀN BỘ dữ liệu ===
        # Dữ liệu quá nhỏ (24 mẫu) để tách train/test rồi mới inner-CV
        # 4 folds × 5 repeats = 20 đánh giá/tổ hợp → ước lượng ổn định
        repeated_cv = RepeatedKFold(n_splits=4, n_repeats=5, random_state=42)

        print(
            "[*] Đang thực hiện Tuning (GridSearch + RepeatedKFold trên toàn bộ dữ liệu)..."
        )
        gb = GradientBoostingSurvivalAnalysis(random_state=42)
        cv = GridSearchCV(gb, param_grid, cv=repeated_cv, n_jobs=-1)
        cv.fit(X, y)  # Dùng toàn bộ 24 mẫu cho CV

        c_cv = cv.best_score_  # Mean CV score — metric chính

        # === Train/Test split để chẩn đoán overfitting (metric phụ) ===
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        diag_model = GradientBoostingSurvivalAnalysis(
            **cv.best_params_, random_state=42
        )
        diag_model.fit(X_train, y_train)
        c_train = diag_model.score(X_train, y_train)
        c_test = diag_model.score(X_test, y_test)

        print("\n" + "=" * 50)
        print(f" THAM SỐ TỐI ƯU: {cv.best_params_}")
        print(f" C-index CV    : {c_cv:.4f}  (mean of 20 folds — metric chính)")
        print(f" C-index Train : {c_train:.4f}  (chẩn đoán overfitting)")
        print(f" C-index Test  : {c_test:.4f}  (trên {len(y_test)} mẫu — tham khảo)")
        print(f" Khoảng cách   : {abs(c_train - c_test) * 100:.1f}%")
        print("=" * 50)

        # === Integrated Brier Score (IBS) — đánh giá calibration + discrimination ===
        self._evaluate_calibration(diag_model, X_train, y_train, X_test, y_test)

        # [P1-1] Refit trên toàn bộ dữ liệu với tham số tối ưu
        print("[*] Refit mô hình trên toàn bộ dữ liệu...")
        final_model = GradientBoostingSurvivalAnalysis(
            **cv.best_params_, random_state=42
        )
        final_model.fit(X, y)
        self.best_model = final_model

        c_full = final_model.score(X, y)
        print(f" C-index Full  : {c_full:.4f}")

        return X_test, y_test

    def _evaluate_calibration(self, model, X_train, y_train, X_test, y_test):
        """Đánh giá calibration bằng IBS và so sánh với KM baseline.

        IBS (Integrated Brier Score) đo cả calibration lẫn discrimination:
        - Calibration: xác suất dự đoán có khớp thực tế không?
        - Discrimination: model xếp hạng tốt không?

        KM baseline: mô hình Kaplan-Meier không dùng features — nếu model
        không thắng KM, features không thêm giá trị thực sự.
        """
        # Chọn time points trong khoảng an toàn của training data
        # Dùng percentile 10-90 để tránh ngoại suy ở biên
        lower = np.percentile(y_train["time"], 10)
        upper = np.percentile(y_train["time"], 90)
        times = np.linspace(lower, upper, 50)

        # --- Model IBS ---
        surv_funcs = model.predict_survival_function(X_test)
        surv_prob = np.vstack([fn(times) for fn in surv_funcs])
        ibs_model = integrated_brier_score(y_train, y_test, surv_prob, times)

        # --- KM Baseline IBS (không dùng features) ---
        km_time, km_prob = kaplan_meier_estimator(y_train["event"], y_train["time"])
        km_func = StepFunction(km_time, km_prob)
        km_surv_prob = np.tile(km_func(times), (len(y_test), 1))
        ibs_km = integrated_brier_score(y_train, y_test, km_surv_prob, times)

        # --- Brier Score tại các mốc thời gian cụ thể ---
        # Chọn 5 mốc đều trong khoảng đánh giá
        time_checkpoints = np.linspace(lower, upper, 5)
        _, bs_model = brier_score(y_train, y_test, surv_prob, times)
        _, bs_km = brier_score(y_train, y_test, km_surv_prob, times)

        # Tìm Brier scores gần nhất với các mốc thời gian
        checkpoint_indices = [np.argmin(np.abs(times - t)) for t in time_checkpoints]

        print("\n" + "-" * 50)
        print(" ĐÁNH GIÁ CALIBRATION (Integrated Brier Score)")
        print("-" * 50)
        print(f" IBS Model     : {ibs_model:.4f}")
        print(f" IBS KM (base) : {ibs_km:.4f}")
        improvement = (1 - ibs_model / ibs_km) * 100 if ibs_km > 0 else 0
        print(f" Cải thiện     : {improvement:.1f}% so với KM baseline")

        if ibs_model < ibs_km:
            print(" => Model TỐT HƠN KM baseline — features thêm giá trị thực sự")
        else:
            print(
                " => CẢNH BÁO: Model KHÔNG tốt hơn KM — features có thể không hữu ích"
            )

        # Thang đánh giá IBS
        if ibs_model < 0.15:
            print(f" => IBS {ibs_model:.4f} < 0.15: Xuất sắc")
        elif ibs_model < 0.20:
            print(f" => IBS {ibs_model:.4f} < 0.20: Tốt")
        elif ibs_model < 0.25:
            print(f" => IBS {ibs_model:.4f} < 0.25: Trung bình")
        else:
            print(f" => IBS {ibs_model:.4f} >= 0.25: Kém (không hơn random)")

        # Brier Score tại các mốc thời gian
        print("\n Brier Score theo thời gian:")
        print(f" {'Giờ':>8s}  {'Model':>8s}  {'KM':>8s}  {'Thắng?':>8s}")
        for idx, t in zip(checkpoint_indices, time_checkpoints):
            winner = "Model" if bs_model[idx] < bs_km[idx] else "KM"
            print(f" {t:8.1f}  {bs_model[idx]:8.4f}  {bs_km[idx]:8.4f}  {winner:>8s}")

        print("-" * 50)

    def final_report(self, last_state, current_runtime):
        # Dự báo B10
        surv_func = self.best_model.predict_survival_function(last_state)[0]
        idx = np.where(surv_func.y <= 0.9)[0]
        b10_time = surv_func.x[idx[0]] if len(idx) > 0 else surv_func.x[-1]

        rul = max(0, b10_time - current_runtime)

        print(f"\n >>> KẾT QUẢ DỰ BÁO CUỐI CÙNG <<<")
        print(f" - Máy đã chạy được  : {current_runtime:.2f} giờ")
        print(f" - Ngưỡng an toàn B10: {b10_time:.2f} giờ")
        print(f" - THỜI GIAN CÒN LẠI : {rul:.2f} GIỜ")
        print(" " + "!" * 30)

        # Vẽ biểu đồ
        plt.figure(figsize=(9, 5))
        plt.step(
            surv_func.x, surv_func.y, where="post", lw=2, label="Survival Probability"
        )
        plt.axhline(0.9, color="red", linestyle="--", label=f"B10 Threshold")
        plt.axvline(x=current_runtime, color="orange", label=f"Current Runtime")
        plt.title("Reliability Analysis (Optimized Gradient Boosting)")
        plt.xlabel("Hours of Operation")
        plt.ylabel("Reliability")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig("ket_qua_pd_m.png")
        print("[+] Đã lưu biểu đồ: ket_qua_pd_m.png")
        plt.show()


# Chạy toàn bộ quy trình
if __name__ == "__main__":
    ai = GrinderAIOptimized()
    try:
        X_all, y_all, last_state, runtime = ai.load_and_preprocess()
        ai.tune_and_train(X_all, y_all)
        ai.final_report(last_state, runtime)
    except Exception as e:
        print(f"Lỗi: {e}")
