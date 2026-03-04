# Grinder Predictive Maintenance

Survival analysis pipeline for predicting grinder equipment failure using sensor data. Trains a Gradient Boosting Survival model on operational cycles extracted from timestamped vibration and temperature readings, then estimates remaining useful life (RUL) via the B10 reliability threshold.

## Quick Start

```bash
uv sync                          # Install dependencies
uv run python yeye_v2.py         # Run full pipeline
```

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/) package manager.

## Data Format

Input file: `grinderdataver2.csv`

| Column          | Type     | Description                                                             |
| --------------- | -------- | ----------------------------------------------------------------------- |
| `Timestamp`     | datetime | Sensor reading timestamp                                                |
| `Vibration_RMS` | float    | Root-mean-square vibration level                                        |
| `Temperature`   | float    | Equipment temperature reading                                           |
| `Status`        | string   | Equipment state: `RUNNING`, `MAINTENANCE_START`, `MAINTENANCE_PROGRESS` |

The pipeline recognizes exactly three statuses. Rows with any other value (including NaN or empty) are silently dropped with a warning count.

### Data Quality Assumptions

The current pipeline assumes the following data conditions. Some violations fail fast, others can degrade quality silently.

| Assumption                                                                     | Where it is handled                                         | Practical risk if violated                                 |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------- | ---------------------------------------------------------- |
| `Timestamp` can be parsed to datetime                                          | `pd.to_datetime` in `yeye_v2.py:49`                         | Pipeline fails early                                       |
| Sensor columns are numeric                                                     | `pd.to_numeric(..., errors="coerce")` in `yeye_v2.py:50-51` | Non-numeric values become NaN and are dropped              |
| Valid statuses are only `RUNNING`, `MAINTENANCE_START`, `MAINTENANCE_PROGRESS` | `KNOWN_STATUSES` in `yeye_v2.py:13-14`                      | Unknown states are skipped, reducing effective sample size |
| Cycles shorter than 1 hour are noise                                           | Duration gate in `yeye_v2.py:94`                            | Very short true events are removed from training           |
| Feature values are finite                                                      | NaN/Inf checks in `yeye_v2.py:137-140`                      | Run aborts if non-finite values survive preprocessing      |
| Inference schema equals training schema                                        | Schema check in `yeye_v2.py:141-142`                        | Run aborts if feature layout changes                       |

The pipeline does not currently enforce physical bounds (for example `Temperature > 0` or non-negative vibration), so domain-level sensor validation remains an operational responsibility.

## Preprocessing

The raw CSV is a flat time series — one row per sensor reading. The pipeline converts it into **operational cycles** suitable for survival analysis:

### 1. Status Gating

Each row is classified against a known status set (`yeye_v2.py:13-14`):

- `RUNNING` — equipment is operational; accumulate sensor readings
- `MAINTENANCE_START` / `MAINTENANCE_PROGRESS` — failure boundary; close the current cycle
- Anything else — skip (unknown/invalid)

### 2. Cycle Boundary Detection

A cycle starts at the first `RUNNING` row after a non-running state and ends when a `MAINTENANCE_*` row appears. The cycle duration (hours) is computed as `(failure_timestamp - start_timestamp) / 3600`. Cycles shorter than 1 hour are discarded as noise (`yeye_v2.py:94`).

### 3. Feature Engineering (per cycle)

For each cycle, 8 statistical features are computed from the accumulated Temperature and Vibration_RMS readings:

| Feature      | Description                             |
| ------------ | --------------------------------------- |
| `temp_mean`  | Mean temperature over the cycle         |
| `vibe_mean`  | Mean vibration over the cycle           |
| `temp_std`   | Standard deviation of temperature       |
| `vibe_std`   | Standard deviation of vibration         |
| `temp_max`   | Maximum temperature reached             |
| `vibe_max`   | Maximum vibration reached               |
| `temp_slope` | Linear trend (OLS slope) of temperature |
| `vibe_slope` | Linear trend (OLS slope) of vibration   |

Slopes require at least 3 readings; shorter cycles get slope = 0.

### 4. Survival Target Construction

Each cycle produces a structured record:

```python
dtype = [("event", bool), ("time", float)]
```

- `event = True` — the cycle ended in a maintenance event (failure observed)
- `time` — cycle duration in hours (time-to-failure)

### 5. Inference State (`last_state`)

If the machine is currently running (no failure boundary yet), the pipeline computes features from the in-progress cycle using the same `extract_cycle_features()` function. This ensures **train/inference feature parity** — the model predicts on the same feature space it was trained on.

Fallback behavior: if no active RUNNING segment exists at prediction time, `last_state` is built from the single last sensor row (`yeye_v2.py:130-134`). In that case, slope features default to 0 because only one sample is available.

### 6. Validation Checks

Before training, the pipeline verifies:

- Feature matrix contains no NaN or Inf values
- `last_state` schema matches training feature columns exactly
- At least 20 cycles extracted (`MIN_CYCLES = 20`)

## Why Gradient Boosting Survival Analysis

Standard classification (fail/not-fail) discards temporal information. Survival analysis models **when** failure occurs, not just **if**. This enables:

- **B10 lifetime estimation** — the operating time at which 10% of units have failed (90% survival probability)
- **Remaining useful life (RUL)** — how many hours remain before the B10 threshold
- **Full survival curves** — probability of survival at any future time point

`GradientBoostingSurvivalAnalysis` from scikit-survival handles censored data natively and captures non-linear feature interactions while remaining controllable for small datasets.

### Alternatives Considered

| Algorithm                             | Why not primary for this dataset                                                                                                                                   |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Cox Proportional Hazards              | Assumes a linear log-risk relationship and proportional hazards over time. With only two sensors and non-linear degradation patterns, this can be too restrictive. |
| Random Survival Forest                | Flexible but tends to need larger sample sizes for stable splits. With ~24 cycles, tree ensembles can become high-variance unless heavily constrained.             |
| Binary classification (fail/not-fail) | Discards failure timing. It cannot directly produce survival curves, B10 lifetime, or time-indexed RUL.                                                            |
| Kaplan-Meier baseline                 | Useful as a reference curve, but feature-agnostic: every machine receives the same survival estimate regardless of current sensor state.                           |

### Why Gradient Boosting Fits Here

- Uses a survival objective that supports right-censoring in the target format (`event`, `time`)
- Captures non-linear relationships through additive weak learners
- Works with strict capacity controls suitable for small data (`max_depth=1`, `min_samples_leaf=5`)
- Produces calibrated survival functions needed for B10 and RUL decisions

> Current dataset note: the extracted cycles in this run are observed maintenance events (`event=True` for all rows), but the pipeline and model remain censoring-capable for future partially observed cycles.

## Pipeline Configuration

### Hyperparameter Search Space

```python
param_grid = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [1],
    "min_samples_leaf": [5],
    "subsample": [0.8, 1.0],
}
```

**18 total combinations.** The grid is deliberately compact — with ~24 training cycles, a large search space risks selecting parameters that exploit fold-specific noise.

`GridSearchCV` runs with `n_jobs=-1` to evaluate combinations in parallel on available CPU cores.

### Nested Cross-Validation

With only ~24 cycles, a single 70/30 train/test split leaves ~7 test samples — far too volatile for reliable evaluation. The pipeline uses **nested CV** to evaluate the entire tuning+training pipeline without data leakage:

```
Outer loop (evaluation):  RepeatedKFold(n_splits=4, n_repeats=5)  → 20 folds
Inner loop (tuning):      KFold(n_splits=3, shuffle=True)          → 3 folds per outer train set
```

### Why these split sizes

For `n = 24` cycles:

| Split                                    | Formula      | Approx size |
| ---------------------------------------- | ------------ | ----------- |
| Outer train (4-fold)                     | `(3/4) * 24` | 18          |
| Outer test (4-fold)                      | `(1/4) * 24` | 6           |
| Inner train (3-fold on outer train)      | `(2/3) * 18` | 12          |
| Inner validation (3-fold on outer train) | `(1/3) * 18` | 6           |

Why outer 4-fold: it keeps test folds large enough (~6) to reduce metric volatility while preserving enough training data for inner tuning.

Why inner 3-fold: it is the lightest stable choice for `GridSearchCV` on small outer-train sets; additional folds increase compute with limited stability gain.

- **Outer loop** produces 20 independent C-index and IBS estimates, each on held-out data the inner loop never saw
- **Inner loop** runs `GridSearchCV` on the outer training fold to find best hyperparameters
- **No repeats on inner loop** — the outer loop's 20 evaluations already cover variance

### Why nested CV avoids leakage

If hyperparameters are tuned and evaluated on the same cross-validation layer, model selection bias inflates reported performance. Nested CV separates these responsibilities:

- Inner CV selects hyperparameters on outer-train data only
- Outer test data remains untouched until final scoring
- Aggregated outer-fold metrics estimate full pipeline generalization (tuning + training)

After nested CV reporting, a **final refit** runs `GridSearchCV` with `RepeatedKFold(n_splits=4, n_repeats=5)` on all data to produce the deployed model.

### Evaluation Metrics

**Concordance Index (C-index):** Measures ranking accuracy — how often the model correctly orders pairs of samples by predicted risk. Range 0–1; 0.5 is random.

**Integrated Brier Score (IBS):** Measures calibration — how close predicted survival probabilities are to observed outcomes, integrated over the time range (10th–90th percentile). Lower is better.

The pipeline compares model IBS against a **Kaplan-Meier baseline** (no features) to quantify whether the engineered features add predictive value beyond the marginal survival distribution.

| IBS Range | Quality   |
| --------- | --------- |
| < 0.15    | Excellent |
| < 0.20    | Good      |
| < 0.25    | Average   |
| ≥ 0.25    | Poor      |

### Parameter Stability Analysis

After nested CV, the pipeline reports what percentage of outer folds selected each hyperparameter value. Stable parameters (one value selected in >80% of folds) indicate robust configuration. Split selections (e.g., `learning_rate` alternating between 0.01 and 0.05) indicate that those values perform similarly on this data.

## Why This Works for Small Datasets

The pipeline is specifically designed for small-sample survival analysis (~24 cycles). Each design choice addresses a concrete small-data risk:

| Design Decision                  | Small-Data Risk Addressed                       | Code Reference       |
| -------------------------------- | ----------------------------------------------- | -------------------- |
| `max_depth=1` (decision stumps)  | Deep trees memorize noise with <30 samples      | `yeye_v2.py:163`     |
| `min_samples_leaf=5`             | Prevents leaves with 1-2 samples that overfit   | `yeye_v2.py:164`     |
| `subsample` in {0.8, 1.0}        | Stochastic boosting reduces variance            | `yeye_v2.py:165`     |
| 18-combination search space      | Large grids find spurious optima on small data  | `yeye_v2.py:160-166` |
| Nested CV (20 outer folds)       | Single split too volatile with 6 test samples   | `yeye_v2.py:174-175` |
| `RepeatedKFold` (not stratified) | Repeats stabilize variance; every sample used   | `yeye_v2.py:174`     |
| `MIN_CYCLES = 20` guard          | Rejects datasets too small for 4×3 nested folds | `yeye_v2.py:17`      |
| `random_state=42` everywhere     | Full reproducibility despite stochastic CV      | `yeye_v2.py:174-175` |
| IBS vs Kaplan-Meier comparison   | Detects if features actually help vs baseline   | `yeye_v2.py:244-248` |

### Limits of This Approach

These controls reduce overfitting risk, but they do not remove small-sample uncertainty.

| Risk                                       | Current mitigation                              | Residual limitation                                     |
| ------------------------------------------ | ----------------------------------------------- | ------------------------------------------------------- |
| High metric variance with tiny folds       | 20 outer evaluations via repeated CV            | Individual folds still use about 6 test cycles          |
| Over-complex trees on small data           | `max_depth=1`, `min_samples_leaf=5`             | Conservative bias may miss subtle interactions          |
| Selection noise in hyperparameter search   | Compact 18-combination grid                     | Similar-performing settings can still swap between runs |
| Data leakage from tuning                   | Nested CV split design                          | No explicit time-ordered holdout test yet               |
| Point predictions for maintenance planning | Full survival curve output                      | No confidence interval on B10/RUL in current code       |
| Censoring support needed for future data   | Survival framework supports `event/time` target | Current extracted dataset is all observed events        |

## Current Results

Results from the latest verified run on `grinderdataver2.csv` (24 cycles extracted):

### Nested CV Performance (20 outer folds)

| Metric              | Value              |
| ------------------- | ------------------ |
| C-index             | 0.8750 ± 0.1168    |
| C-index range       | 0.5000 – 1.0000    |
| IBS (model)         | 0.0544 ± 0.0016    |
| IBS (KM baseline)   | 0.2497 ± 0.0079    |
| Improvement over KM | 78.2%              |
| IBS quality         | Excellent (< 0.15) |

### Reading These Numbers at n~24

- `C-index = 0.8750 ± 0.1168` is directionally strong, but fold-to-fold volatility is expected with about 6 test samples per outer fold.
- `IBS = 0.0544` is excellent and substantially better than KM baseline, but still measured under the current dataset regime and time window selection (`yeye_v2.py:232-233`).
- `B10 = 1117h` and `RUL = 535h` are point estimates from one inferred state, not interval estimates. Use them as planning signals, not absolute deadlines.
- Final refit score (`0.9000`) comes from the full-data CV refit stage (`yeye_v2.py:224`), while `0.8750` is the nested outer-fold estimate. They answer different questions and are expected to differ.

### Parameter Stability

| Parameter          | Selection across 20 folds        |
| ------------------ | -------------------------------- |
| `max_depth`        | 1 → 100%                         |
| `min_samples_leaf` | 5 → 100%                         |
| `subsample`        | 1.0 → 100%                       |
| `learning_rate`    | 0.01 → 55%, 0.05 → 40%, 0.1 → 5% |
| `n_estimators`     | 50 → 45%, 100 → 20%, 200 → 35%   |

Core regularization parameters are completely stable. Only `learning_rate` and `n_estimators` show the expected trade-off (fewer trees + higher rate vs more trees + lower rate).

### Final Model (refit on all data)

| Parameter          | Value  |
| ------------------ | ------ |
| `learning_rate`    | 0.01   |
| `max_depth`        | 1      |
| `min_samples_leaf` | 5      |
| `n_estimators`     | 200    |
| `subsample`        | 0.8    |
| C-index (CV)       | 0.9000 |

### Prediction

| Metric                | Value      |
| --------------------- | ---------- |
| Current runtime       | 582 hours  |
| B10 lifetime          | 1117 hours |
| Remaining useful life | 535 hours  |

## Known Limitations

1. **No uncertainty intervals on B10/RUL**
   - The implementation reports point estimates only (`yeye_v2.py:303-314`).
2. **No explicit temporal holdout experiment**
   - Validation uses shuffled K-fold strategy; time-order robustness is not yet benchmarked.
3. **Single-machine training context**
   - Reported performance is from one dataset and should not be assumed fleet-wide without additional validation.
4. **All extracted training cycles are observed events**
   - Current cycle extraction appends `event=True` for each cycle (`yeye_v2.py:99`), so mixed censoring behavior is not empirically stress-tested on this dataset.
5. **Data quality dependence on source logging**
   - Unknown statuses and coerced non-numeric rows reduce usable data, which can materially affect small-sample model stability.

## Model Governance and Monitoring

Recommended operating guardrails for this model:

| Trigger                          | Suggested threshold                                               | Action                                                          |
| -------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------------- |
| New completed cycles accumulated | Every 3-5 new cycles                                              | Re-run nested CV and compare with current baseline              |
| C-index degradation              | Mean outer C-index < 0.75 across two consecutive reruns           | Inspect data quality and retrain                                |
| Feature value drift              | Large range shift vs documented min/max from preprocessing output | Validate sensors before trusting prediction                     |
| KM parity/loss                   | Model IBS >= KM IBS                                               | Treat model as not adding value; retrain before operational use |
| New unseen status values         | Any status outside `KNOWN_STATUSES`                               | Update status mapping and revalidate pipeline                   |

Operational decision policy:

- Treat RUL as a decision input, not an autonomous maintenance command.
- Apply a safety buffer in scheduling due to missing confidence intervals.
- Keep versioned run records (git SHA + key metrics) for auditability and drift tracking.

## Roadmap

Prioritized technical improvements for the next iteration:

1. **Add uncertainty intervals (high impact)**
   - Report bootstrap confidence intervals for C-index, IBS, B10, and RUL to quantify uncertainty with small sample size.
2. **Add temporal robustness validation (high impact)**
   - Compare current shuffled nested CV with a time-ordered split experiment to detect sensitivity to temporal drift.
3. **Add feature contribution analysis (medium impact)**
   - Add permutation importance or ablation tests to quantify the contribution of each engineered feature.
4. **Expand calibration diagnostics (medium impact)**
   - Add time-sliced Brier diagnostics or calibration plots to verify probability quality over early/mid/late horizons.
5. **Define retraining policy (medium impact)**
   - Introduce concrete retraining triggers (e.g., data volume threshold, degradation in C-index/IBS, or shift in status distribution).
6. **Formalize run logging (medium impact)**
   - Persist nested CV metrics and selected parameters per run for trend analysis and governance audits.
7. **Add temporal holdout validation (high impact)**
   - Complement shuffled nested CV with a time-ordered experiment to assess drift sensitivity.
8. **Bootstrap B10/RUL uncertainty bands (high impact)**
   - Estimate percentile intervals around B10 and RUL to support risk-aware maintenance windows.

These are roadmap items and are not part of the current implementation in `yeye_v2.py`.

## Outputs

| File               | Description                                                       |
| ------------------ | ----------------------------------------------------------------- |
| `ket_qua_pd_m.png` | Survival curve plot with B10 threshold and current runtime marker |
| Console output     | Full nested CV report, parameter stability, final prediction      |

## Project Structure

```
./
├── yeye_v2.py            # Main script — GrinderAIOptimized class
├── grinderdataver2.csv   # Input: grinder sensor data
├── ket_qua_pd_m.png      # Output: reliability analysis plot
├── pyproject.toml         # Dependencies and Python version
└── uv.lock                # Locked dependency versions
```

## Dependencies

- **scikit-survival** — Gradient Boosting Survival Analysis, Kaplan-Meier, IBS
- **pandas** — Data loading and manipulation
- **numpy** — Numerical operations, structured arrays
- **matplotlib** — Survival curve visualization
- **scikit-learn** — GridSearchCV, KFold, RepeatedKFold (transitive via scikit-survival)
