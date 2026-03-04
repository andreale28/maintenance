# maintenance

Predictive maintenance for grinder equipment using survival analysis.

## Tech Stack

- **Language:** Python 3.12
- **Package Manager:** uv
- **ML:** scikit-survival (GradientBoostingSurvivalAnalysis)
- **Data:** pandas, numpy
- **Visualization:** matplotlib

## Structure

```
./
├── yeye_v2.py            # Main script — GrinderAIOptimized class
├── grinderdataver2.csv   # Input: grinder sensor data (Timestamp, Vibration_RMS, Temperature, Status)
├── ket_qua_pd_m.png      # Output: reliability analysis plot
├── pyproject.toml         # Dependencies and Python version
└── uv.lock                # Locked dependency versions
```

## Commands

```bash
uv run python yeye_v2.py  # Run full analysis pipeline (validated)
uv sync                   # Install/sync dependencies
```

## Code Example (yeye_v2.py:155-176)

```python
def tune_and_train(self, X, y):
    param_grid = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [1],
        "min_samples_leaf": [5],
        "subsample": [0.8, 1.0],
    }
    # Nested Cross-Validation (18 combinations)
    outer_cv = RepeatedKFold(n_splits=4, n_repeats=5, random_state=42)
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)
```

## Pipeline

1. `load_and_preprocess()` — Read CSV, extract RUNNING cycles with 8 engineered features per cycle
2. `tune_and_train()` — Nested CV: outer RepeatedKFold(4,5) for evaluation, inner GridSearchCV(3-fold) for tuning
3. `final_report()` — Predict B10 lifetime, compute RUL, save survival plot

## Conventions

- Vietnamese comments throughout codebase
- Structured array dtype for survival data: `[('event', bool), ('time', float)]`
- B10 threshold = 0.9 survival probability
- MIN_CYCLES = 20 (minimum for nested CV)

## Boundaries

| Always                          | Ask First              | Never                       |
| ------------------------------- | ---------------------- | --------------------------- |
| Use `uv run` to execute Python  | Change model algorithm | Delete grinderdataver2.csv  |
| Validate with C-index nested CV | Add new dependencies   | Modify .opencode/ structure |
| Keep random_state=42 for repro  | Change param_grid      | Force push to master        |
