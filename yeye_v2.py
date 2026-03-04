import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import Counter
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.functions import StepFunction
from sklearn.model_selection import GridSearchCV, RepeatedKFold, KFold

# [P1-2] Định nghĩa rõ ràng các trạng thái hợp lệ
KNOWN_FAILURE = {"MAINTENANCE_START", "MAINTENANCE_PROGRESS"}
KNOWN_STATUSES = {"RUNNING"} | KNOWN_FAILURE

# [P2] Số chu kỳ tối thiểu cho Nested CV (outer 4-fold, inner 3-fold → train nhỏ nhất = n/2)
MIN_CYCLES = 20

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
                f"để thực hiện Nested Cross-Validation (outer 4-fold, inner 3-fold)"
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

        # Xuất dữ liệu chu kỳ ra CSV để tự kiểm tra
        output_path = "preprocessed_cycles.csv"
        data.to_csv(output_path, index=False)
        print(f"[+] Đã xuất {len(data)} chu kỳ ra: {output_path}")

        return X, y, last_state, current_runtime

    def tune_and_train(self, X, y):
        # Dải tham số — thiết kế cho small-data (~24 chu kỳ)
        # max_depth=1: Decision Stumps — tránh overfitting triệt để
        # min_samples_leaf=5: mỗi lá cần ≥5 mẫu
        # subsample < 1.0: Stochastic Gradient Boosting — giảm overfitting
        param_grid = {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [1],
            "min_samples_leaf": [5],
            "subsample": [0.8, 1.0],
        }

        # === Nested Cross-Validation ===
        # ~24 chu kỳ → single train/test split quá volatile (chỉ ~7 test samples)
        # Nested CV đánh giá toàn bộ pipeline (tuning + training) không data leakage:
        #   Outer: đánh giá performance trên mọi dữ liệu (repeated cho ổn định)
        #   Inner: GridSearchCV tìm tham số tối ưu (3-fold — không cần repeats vì
        #          outer loop đã cover variance qua 20 lần đánh giá)
        outer_cv = RepeatedKFold(n_splits=4, n_repeats=5, random_state=42)
        inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)

        c_scores = []
        ibs_model_scores = []
        ibs_km_scores = []
        fold_params = []

        n_outer = outer_cv.get_n_splits(X)
        print(f"[*] Nested Cross-Validation ({n_outer} outer folds)...")
        print("    Outer: RepeatedKFold(4 folds × 5 repeats)")
        print("    Inner: GridSearchCV với KFold(3 folds)")

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X), 1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Inner CV: tìm tham số tối ưu trên outer train fold
            gb = GradientBoostingSurvivalAnalysis(random_state=42)
            search = GridSearchCV(gb, param_grid, cv=inner_cv, n_jobs=-1)
            search.fit(X_train, y_train)

            # Đánh giá trên outer test fold (không leakage)
            c_test = search.score(X_test, y_test)
            c_scores.append(c_test)
            fold_params.append(search.best_params_)

            # IBS per fold
            ibs_m, ibs_k = self._compute_fold_ibs(
                search.best_estimator_, X_test, y_train, y_test
            )
            if ibs_m is not None:
                ibs_model_scores.append(ibs_m)
                ibs_km_scores.append(ibs_k)

            if fold_idx % 5 == 0:
                print(f"    ... {fold_idx}/{n_outer} outer folds done")

        # === Báo cáo kết quả tổng hợp ===
        self._report_nested_cv(c_scores, ibs_model_scores, ibs_km_scores, fold_params)

        # === Final: tune trên TOÀN BỘ dữ liệu, refit ===
        print("\n[*] Final tuning + refit trên toàn bộ dữ liệu...")
        final_cv = RepeatedKFold(n_splits=4, n_repeats=5, random_state=42)
        gb = GradientBoostingSurvivalAnalysis(random_state=42)
        final_search = GridSearchCV(gb, param_grid, cv=final_cv, n_jobs=-1)
        final_search.fit(X, y)
        self.best_model = final_search.best_estimator_

        print(f" THAM SỐ TỐI ƯU: {final_search.best_params_}")
        print(f" C-index CV (toàn bộ): {final_search.best_score_:.4f}")

    def _compute_fold_ibs(self, model, X_test, y_train, y_test):
        """Compute IBS cho model và KM baseline trên một outer fold.

        Returns (ibs_model, ibs_km) hoặc (None, None) nếu thất bại.
        """
        try:
            lower = np.percentile(y_train["time"], 10)
            upper = np.percentile(y_train["time"], 90)
            if upper <= lower:
                return None, None
            times = np.linspace(lower, upper, 50)

            # Model IBS
            surv_funcs = model.predict_survival_function(X_test)
            surv_prob = np.vstack([fn(times) for fn in surv_funcs])
            ibs_model = integrated_brier_score(y_train, y_test, surv_prob, times)

            # KM baseline IBS (không dùng features)
            km_time, km_prob = kaplan_meier_estimator(y_train["event"], y_train["time"])
            km_func = StepFunction(km_time, km_prob)
            km_surv_prob = np.tile(km_func(times), (len(y_test), 1))
            ibs_km = integrated_brier_score(y_train, y_test, km_surv_prob, times)

            return ibs_model, ibs_km
        except Exception:
            return None, None

    def _report_nested_cv(self, c_scores, ibs_model_scores, ibs_km_scores, fold_params):
        """In kết quả tổng hợp Nested CV với phân tích ổn định tham số."""
        n = len(c_scores)
        c_arr = np.array(c_scores)

        print(f"\n{'=' * 55}")
        print(f" NESTED CV ({n} outer folds)")
        print(f"{'=' * 55}")
        print(f" C-index        : {c_arr.mean():.4f} ± {c_arr.std():.4f}")
        print(f"   min={c_arr.min():.4f}  max={c_arr.max():.4f}")

        if ibs_model_scores:
            ibs_m = np.array(ibs_model_scores)
            ibs_k = np.array(ibs_km_scores)
            print(f" IBS Model      : {ibs_m.mean():.4f} ± {ibs_m.std():.4f}")
            print(f" IBS KM (base)  : {ibs_k.mean():.4f} ± {ibs_k.std():.4f}")
            improvement = (
                (1 - ibs_m.mean() / ibs_k.mean()) * 100 if ibs_k.mean() > 0 else 0
            )
            print(f" Cải thiện      : {improvement:.1f}% so với KM baseline")

            if ibs_m.mean() < ibs_k.mean():
                print(" => Model TỐT HƠN KM — features thêm giá trị")
            else:
                print(" => CẢNH BÁO: Model KHÔNG tốt hơn KM")

            mean_ibs = ibs_m.mean()
            if mean_ibs < 0.15:
                print(f" => IBS {mean_ibs:.4f} < 0.15: Xuất sắc")
            elif mean_ibs < 0.20:
                print(f" => IBS {mean_ibs:.4f} < 0.20: Tốt")
            elif mean_ibs < 0.25:
                print(f" => IBS {mean_ibs:.4f} < 0.25: Trung bình")
            else:
                print(f" => IBS {mean_ibs:.4f} >= 0.25: Kém")
        else:
            print(" IBS            : không tính được (dữ liệu không đủ)")

        # Phân tích ổn định tham số
        print(f"\n{'-' * 55}")
        print(" ỔN ĐỊNH THAM SỐ (% folds chọn mỗi giá trị)")
        print(f"{'-' * 55}")
        all_keys = sorted(fold_params[0].keys())
        for key in all_keys:
            counts = Counter(p[key] for p in fold_params)
            parts = [f"{v}→{c / n * 100:.0f}%" for v, c in sorted(counts.items())]
            print(f"   {key}: {', '.join(parts)}")
        print(f"{'=' * 55}")

    def final_report(self, last_state, current_runtime):
        # Dự báo B10
        surv_func = self.best_model.predict_survival_function(last_state)[0]
        idx = np.where(surv_func.y <= 0.9)[0]
        b10_time = surv_func.x[idx[0]] if len(idx) > 0 else surv_func.x[-1]

        rul = max(0, b10_time - current_runtime)

        print("\n >>> KẾT QUẢ DỰ BÁO CUỐI CÙNG <<<")
        print(f" - Máy đã chạy được  : {current_runtime:.2f} giờ")
        print(f" - Ngưỡng an toàn B10: {b10_time:.2f} giờ")
        print(f" - THỜI GIAN CÒN LẠI : {rul:.2f} GIỜ")
        print(" " + "!" * 30)

        # Vẽ biểu đồ
        plt.figure(figsize=(9, 5))
        plt.step(
            surv_func.x, surv_func.y, where="post", lw=2, label="Survival Probability"
        )
        plt.axhline(0.9, color="red", linestyle="--", label="B10 Threshold")
        plt.axvline(x=current_runtime, color="orange", label="Current Runtime")
        plt.title("Reliability Analysis (Optimized Gradient Boosting)")
        plt.xlabel("Hours of Operation")
        plt.ylabel("Reliability")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig("ket_qua_pd_m.png")
        print("[+] Đã lưu biểu đồ: ket_qua_pd_m.png")


# Chạy toàn bộ quy trình
if __name__ == "__main__":
    ai = GrinderAIOptimized()
    try:
        X_all, y_all, last_state, runtime = ai.load_and_preprocess()
        ai.tune_and_train(X_all, y_all)
        ai.final_report(last_state, runtime)
    except Exception as e:
        print(f"Lỗi: {e}")
