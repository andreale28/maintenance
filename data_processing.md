# Data Processing Pipeline — Technical Documentation

## Overview

The `load_and_preprocess()` method in `yeye_v2.py` transforms raw sensor data into structured survival analysis inputs. It converts a time-series CSV of individual sensor readings into **cycle-level observations**, where each cycle represents one complete run-to-failure episode of the grinder equipment.

**Input:** `grinderdataver2.csv` — ~5,900 rows of timestamped sensor readings.

**Output:** 4 objects consumed by the training and prediction pipeline:

| Output            | Type                                              | Purpose                                       |
| ----------------- | ------------------------------------------------- | --------------------------------------------- |
| `X`               | DataFrame (n_cycles × 8)                          | Feature matrix for training                   |
| `y`               | Structured array `[(event, bool), (time, float)]` | Survival targets (did it fail? how long?)     |
| `last_state`      | DataFrame (1 × 8)                                 | Current machine condition for RUL prediction  |
| `current_runtime` | float                                             | Hours elapsed in the current incomplete cycle |

---

## Stage 1: Load and Clean

**Code reference:** `yeye_v2.py:36–52`

### Steps

- **Locate the CSV file** — tries `grinderdataver2.csv`, then a fallback filename. Raises `FileNotFoundError` if neither exists.
- **Read into DataFrame** — `pd.read_csv()` produces a DataFrame with 4 columns:
  - `Timestamp` — when the reading was taken
  - `Vibration_RMS` — vibration sensor value
  - `Temperature` — temperature sensor value
  - `Status` — machine state (`RUNNING`, `MAINTENANCE_START`, `MAINTENANCE_PROGRESS`, or unknown)
- **Parse and coerce types:**
  - `Timestamp` → `datetime` via `pd.to_datetime()`
  - `Vibration_RMS` and `Temperature` → numeric via `pd.to_numeric(errors="coerce")` (invalid values become NaN)
- **Drop incomplete rows** — any row missing Vibration or Temperature is removed
- **Sort chronologically** — ensures the state machine processes events in time order

### Data Quality Enforcement

| Check                     | Method                           | Failure Mode              |
| ------------------------- | -------------------------------- | ------------------------- |
| File exists               | `os.path.exists()`               | `FileNotFoundError`       |
| Numeric columns are valid | `pd.to_numeric(errors="coerce")` | Invalid → NaN → dropped   |
| No missing sensor values  | `dropna(subset=[...])`           | Incomplete rows discarded |
| Temporal ordering         | `sort_values("Timestamp")`       | Misordered rows corrected |

---

## Stage 2: Cycle Extraction

**Code reference:** `yeye_v2.py:75–103`

### Why Cycle Extraction Is Necessary

The raw CSV contains **row-level sensor readings** — one row per timestamp, ~5,900 total. But the question we need to answer is **cycle-level**: "how long will the machine run before it fails?"

Without cycle extraction:

- There is no unit of observation suitable for survival analysis
- There is no way to compute "time to failure" (the target variable)
- Variable-length sequences of readings cannot feed directly into `GradientBoostingSurvivalAnalysis`

Cycle extraction solves all three problems by transforming `~5,900 rows → 24 cycles`, where each cycle is one complete run-to-failure episode with a fixed-size feature vector.

```
Raw data (row-level):                   Cycles (unit of analysis):
┌──────────────────────────────┐        ┌──────────────────────────────┐
│ 10:00  RUNNING  vib=2.1 t=45│        │ Cycle 1:                     │
│ 10:05  RUNNING  vib=2.3 t=46│        │   duration: 14.5 hours       │
│ 10:10  RUNNING  vib=2.5 t=47│        │   event: True (failed)       │
│ ...    (hundreds of rows)    │        │   vibe_mean=3.1, temp_max=62 │
│ 00:30  MAINTENANCE_START     │        │   vibe_slope=0.04 (trending) │
├──────────────────────────────┤        ├──────────────────────────────┤
│ 02:00  RUNNING  vib=1.9 t=44│        │ Cycle 2:                     │
│ ...                          │        │   duration: 8.2 hours        │
│ 10:12  MAINTENANCE_START     │        │   event: True (failed)       │
└──────────────────────────────┘        │   vibe_mean=2.8, temp_max=58 │
                                        └──────────────────────────────┘
```

### The State Machine

The extraction algorithm iterates row-by-row through the chronologically sorted DataFrame. It operates as a **2-state machine**:

```
              ┌─────────────────────────────────────────────┐
              │                                             │
         ┌────▼────┐    RUNNING row           ┌─────────────┴────┐
         │  IDLE   │ ────────────────────────▶ │  ACCUMULATING    │
         │(start_t │    (set start_t,          │  (collecting     │◄──┐
         │ = None) │     begin collecting)     │   sensor data)   │   │ RUNNING
         └────┬────┘                           └───────┬──────────┘───┘ (append)
              │                                        │
              │ MAINTENANCE_* row                      │ MAINTENANCE_* row
              │ (no active cycle                       │ (= CYCLE BOUNDARY)
              │  → ignore)                             ▼
              │                                 ┌─────────────┐
              │                                 │  duration =  │
              │                                 │  end - start │
              │                                 └──────┬──────┘
              │                       ┌────────────────┼────────────────┐
              │                       │ > 1 hour       │                │ ≤ 1 hour
              │                       ▼                │                ▼
              │              ┌────────────────┐        │        ┌──────────┐
              │              │ Extract 8      │        │        │ Discard  │
              │              │ features →     │        │        │ (too     │
              │              │ save cycle     │        │        │  short)  │
              │              └───────┬────────┘        │        └────┬─────┘
              │                      └─────────────────┼─────────────┘
              │                                        │
              │                                 Reset to IDLE
              └◄───────────────────────────────────────┘
```

### State Transitions

**State: IDLE** (`start_t` is `None`)

- **RUNNING row** → transition to ACCUMULATING: set `start_t = row.Timestamp`, begin collecting sensor readings
- **MAINTENANCE_START / MAINTENANCE_PROGRESS row** → stay IDLE (no active cycle to end)
- **Unknown status** → increment `unknown_count`, skip row

**State: ACCUMULATING** (`start_t` is set, `t_list` and `v_list` collecting readings)

- **RUNNING row** → stay in ACCUMULATING: append `Temperature` to `t_list`, `Vibration_RMS` to `v_list`
- **MAINTENANCE_START / MAINTENANCE_PROGRESS row** → **cycle boundary detected**:
  1. Compute `duration = (row.Timestamp - start_t)` in hours
  2. If `duration > 1.0 hour`: extract 8 features from accumulated readings → save as one cycle with `event=True`
  3. If `duration ≤ 1.0 hour`: discard (too short to be a meaningful operating cycle)
  4. Reset to IDLE: `start_t = None`, clear `t_list` and `v_list`
- **Unknown status** → increment `unknown_count`, skip row

### Valid Statuses

Defined as module-level constants (`yeye_v2.py:13–14`):

```python
KNOWN_FAILURE = {"MAINTENANCE_START", "MAINTENANCE_PROGRESS"}
KNOWN_STATUSES = {"RUNNING"} | KNOWN_FAILURE
```

Any status not in `KNOWN_STATUSES` is logged and skipped.

### The 8 Engineered Features

**Code reference:** `yeye_v2.py:54–73` (`extract_cycle_features()`)

Each cycle's raw sensor readings (variable-length lists of Temperature and Vibration_RMS values) are compressed into a **fixed-size vector of 8 features**. This is necessary because cycles have different lengths (one cycle might have 50 readings, another 500), and `GradientBoostingSurvivalAnalysis` requires fixed-size input.

| Feature      | Formula                  | What It Captures                                                 |
| ------------ | ------------------------ | ---------------------------------------------------------------- |
| `temp_mean`  | `np.mean(temp)`          | Average operating temperature — higher means more thermal stress |
| `vibe_mean`  | `np.mean(vibe)`          | Average vibration level — higher means more mechanical stress    |
| `temp_std`   | `np.std(temp, ddof=0)`   | Temperature variability — erratic readings suggest instability   |
| `vibe_std`   | `np.std(vibe, ddof=0)`   | Vibration variability — fluctuations may indicate degradation    |
| `temp_max`   | `np.max(temp)`           | Peak temperature — even one spike can indicate a thermal problem |
| `vibe_max`   | `np.max(vibe)`           | Peak vibration — mechanical stress spikes correlate with wear    |
| `temp_slope` | `np.polyfit(x, temp, 1)` | Temperature trend over time — rising slope = getting hotter      |
| `vibe_slope` | `np.polyfit(x, vibe, 1)` | Vibration trend over time — rising slope = progressive wear      |

**Slope calculation note:** `calc_slope()` requires at least 3 data points to fit a meaningful linear regression. If fewer than 3 readings exist, slope defaults to `0.0`.

### Feature Design Rationale

The features are designed to capture complementary aspects of machine behavior during each cycle:

| Feature Type | Signal                                                                                             |
| ------------ | -------------------------------------------------------------------------------------------------- |
| **Mean**     | Baseline operating condition — cycles running hotter or with more vibration are riskier            |
| **Std**      | Stability — erratic, noisy readings suggest mechanical or thermal instability                      |
| **Max**      | Peak stress — even brief extreme values can accelerate wear or trigger failure                     |
| **Slope**    | Degradation trend — a positive slope means the machine is getting worse over time within the cycle |

The model learns patterns like: "cycles where `vibe_slope` is high and `temp_max` exceeds a threshold tend to fail after fewer hours."

### Duration Threshold

Cycles shorter than 1.0 hour are discarded (`yeye_v2.py:94`). This filters out:

- Spurious start/stop events
- Maintenance test runs
- Data artifacts from brief status transitions

---

## Stage 3: Validation and Output Construction

**Code reference:** `yeye_v2.py:110–158`

### Minimum Cycle Guard

```python
MIN_CYCLES = 20
```

At least 20 cycles are required. This constraint comes from the nested cross-validation design:

- Outer CV: 4-fold → smallest test set = `n/4 = 5` samples
- Inner CV: 3-fold on outer train → smallest inner train = `n * 3/4 * 2/3 = n/2`
- With `n=20`, the smallest inner training set has 10 samples — the practical minimum for fitting a gradient boosting model

### Feature Matrix (X) and Survival Target (y)

```python
X = data[FEATURE_COLUMNS]  # DataFrame: n_cycles × 8
y = np.empty(len(data), dtype=[("event", bool), ("time", float)])
```

- **X** — one row per cycle, 8 feature columns, used as input to the survival model
- **y** — scikit-survival's required structured array format:
  - `event`: `True` if the cycle ended in failure (all current cycles are observed failures)
  - `time`: duration of the cycle in hours (the survival time)

### Current Machine State (`last_state`)

**Code reference:** `yeye_v2.py:122–135`

`last_state` captures the machine's current operating condition for prediction. It is constructed differently depending on how the data ends:

| Data ends in...              | Construction                                        | `current_runtime`                      |
| ---------------------------- | --------------------------------------------------- | -------------------------------------- |
| **ACCUMULATING** (mid-cycle) | Extract 8 features from partial `t_list` / `v_list` | Hours from `start_t` to last timestamp |
| **IDLE** (after maintenance) | Extract 8 features from single last row (fallback)  | `0.0`                                  |

`last_state` uses the **same `extract_cycle_features()` function** and the **same 8 columns in the same order** as X. This schema consistency is enforced by a runtime check (`yeye_v2.py:141`).

### Sanity Checks

Three validation guards before returning (`yeye_v2.py:137–142`):

| Check                            | What It Prevents                                           |
| -------------------------------- | ---------------------------------------------------------- |
| `X` contains no NaN/Inf          | Corrupted features from bad sensor data reaching the model |
| `last_state` contains no NaN/Inf | Invalid prediction input causing silent model errors       |
| `last_state` schema matches `X`  | Feature mismatch between training and inference            |

### CSV Export

After validation, the preprocessed cycles are exported to `preprocessed_cycles.csv` (`yeye_v2.py:154–156`) for manual inspection. This file contains all columns: `time`, `event`, and the 8 features.

---

## How Outputs Support Downstream Use

### Training (`tune_and_train`)

**X** (24 × 8) and **y** (24 structured events) feed into scikit-survival's `GradientBoostingSurvivalAnalysis` via nested cross-validation. The model learns: given these 8 feature values, what is the survival curve (probability of still running at time _t_)?

### Prediction (`final_report`)

**`last_state`** (1 × 8) represents the machine's current run. The trained model produces a survival curve for this specific operating condition:

```
Training cycles:                    Current state:
┌────────────────┐                  ┌────────────────┐
│ Cycle 1: X₁,y₁│                  │ last_state: X*  │  (same 8 features)
│ Cycle 2: X₂,y₂│  → model.fit()  │ runtime: 582h   │
│ ...            │                  └───────┬────────┘
│ Cycle 24       │                          │
└────────────────┘                  model.predict_survival_function(X*)
                                            │
                                    ┌───────▼─────────┐
                                    │ B10 = 1117 hours │
                                    │ RUL = 535 hours  │
                                    └─────────────────┘
```

- **B10** — the time where survival probability drops to 90% (10% chance of failure)
- **RUL** — Remaining Useful Life = B10 − `current_runtime`
- **`current_runtime`** provides the reference point for computing how much operating time remains before recommended maintenance

---

## Summary

| Stage                | Input                  | Output                                | Key Logic                             |
| -------------------- | ---------------------- | ------------------------------------- | ------------------------------------- |
| 1. Load & Clean      | CSV file               | Clean, sorted DataFrame               | Type coercion, NaN removal, time sort |
| 2. Cycle Extraction  | Row-level readings     | List of cycle dicts (time + features) | 2-state machine: IDLE ↔ ACCUMULATING  |
| 3. Validate & Output | Cycle list + raw state | X, y, last_state, current_runtime     | MIN_CYCLES guard, schema checks       |
