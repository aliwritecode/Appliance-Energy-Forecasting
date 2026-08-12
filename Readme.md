# Appliance Energy Forecasting

Reproducible time-series case study for forecasting household appliance energy use from the UCI **Appliances Energy Prediction** dataset.

The pipeline compares:

1. Lecture-1 benchmarks (mean, naive, daily/weekly seasonal naive, drift)
2. SARIMA / SARIMAX with AIC-based order selection
3. Feature-based XGBoost with lag, rolling, calendar, weather, and sensor covariates
4. A zero-shot Chronos-Bolt foundation model

All models are scored on the same **24-hour** forecast window after a **14-day** hold-out.

## Project aim

Forecast short-term appliance energy demand and check whether more complex models beat simple seasonal benchmarks.

Main questions:

1. Which benchmark is strongest, and what does that say about daily vs weekly structure?
2. Does SARIMA/SARIMAX improve on that benchmark?
3. Do lag, rolling, time-of-day, weather, and indoor sensor features help XGBoost?
4. Does Chronos outperform the simpler models enough to justify the extra complexity?
5. Which covariates are genuinely known at the forecast origin?
6. Which model is most practical for smart-home energy forecasting?

## Dataset

Source (also available as a local copy `energydata_complete.csv`):

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv
```

| Item | Value |
|---|---|
| Target | `Appliances` (Wh) |
| Original sampling | every 10 minutes |
| Working frequency | hourly means (`resample("h").mean()`) |
| Variables | indoor temperatures `T1`–`T9`, humidities `RH_1`–`RH_9`, outdoor weather (`T_out`, `RH_out`, pressure, wind, visibility, dew point), lights |

Random columns `rv1` / `rv2` are dropped and never used as features.

## Forecasting design

| Setting | Choice |
|---|---|
| Horizon | 24 hours |
| Hold-out | final 14 days (`test_steps = 14 * 24`) |
| Evaluation window | first 24 hours of the hold-out |
| Train end / origin | 2016-05-13 18:00 |
| Eval window | 2016-05-13 19:00 → 2016-05-14 18:00 |
| Metrics | MAE, RMSE, MASE, Bias |

This matches “last 14 days as test period” while still producing a genuine **24-hour** forecast from one origin.

## Repository structure

```text
Assignment 2/
├── README.md
├── requirements.txt
├── pytest.ini
├── energydata_complete.csv          # local UCI copy
├── run_demo_pipeline.py             # original assignment demo script
│
├── data/
│   └── processed/
│       └── appliance_hourly.csv
│
├── notebooks/
│   ├── 01_data_eda_stationarity.ipynb
│   └── 02_modelling_and_evaluation.ipynb
│
├── src/appliance_energy/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── stationarity.py
│   ├── evaluation.py
│   ├── plotting.py
│   └── models/
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
│
├── scripts/
│   └── run_pipeline.py              # main runnable pipeline
│
├── outputs/
│   ├── figures/
│   ├── forecasts/
│   ├── metrics/
│   └── model_objects/
│
└── tests/
    ├── test_data.py
    ├── test_features.py
    └── test_evaluation.py
```

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Key packages: `pandas`, `statsmodels`, `scikit-learn`, `xgboost`, `torch`, `chronos-forecasting`.

## Running the pipeline

From the project root:

```bash
source .venv/bin/activate
python scripts/run_pipeline.py
```

The script will:

1. Load the local CSV (or download from UCI if missing)
2. Resample to hourly means and save `data/processed/appliance_hourly.csv`
3. Run EDA + ADF/KPSS stationarity tests + ACF/PACF plots
4. Fit all benchmarks on the 24-hour horizon
5. Run the SARIMA AIC grid (`p=0..6`, `d=0..2`, `q=0..6`) with seasonal order `(1,1,1,24)`
6. Fit SARIMAX with selected exogenous variables
7. Fit XGBoost with nested feature-group ablations
8. Forecast with Chronos-Bolt-tiny (zero-shot)
9. Save forecasts, metrics, and figures under `outputs/`

The AIC grid is cached at `outputs/metrics/sarima_aic_grid.csv`. Later runs reuse it.

### Tests

```bash
pytest
```

### Notebooks

- `notebooks/01_data_eda_stationarity.ipynb` — Parts 1–2 exploration
- `notebooks/02_modelling_and_evaluation.ipynb` — loads saved forecasts/metrics after the pipeline has run

## Models implemented

### Benchmarks

| Model | Rule |
|---|---|
| Mean | training-set average |
| Naive | last observed value |
| Daily seasonal naive | same hour yesterday (`lag 24`) |
| Weekly seasonal naive | same hour last week (`lag 168`) |
| Drift | last value + linear slope across the training period |

### SARIMA / SARIMAX

- Daily seasonality: `s = 24`
- Non-seasonal orders searched by AIC: `p ∈ [0,6]`, `d ∈ [0,2]`, `q ∈ [0,6]`
- Seasonal order fixed after EDA: `(P,D,Q,s) = (1,1,1,24)`
- Selected model: **SARIMA(0,1,6)×(1,1,1,24)**
- Residual ACF + residual distribution plots
- 24-hour forecasts with 95% confidence intervals
- SARIMAX exogenous set: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `T_out`, `RH_out`

### XGBoost

Feature groups (nested ablation):

```text
lags only
→ + rolling windows
→ + time-of-day / day-of-week
→ + outdoor weather
→ + indoor temperature & humidity
```

Forecasts are produced recursively over the 24-hour horizon so lag features only use past (or previously predicted) target values.

### Chronos

Zero-shot `amazon/chronos-bolt-tiny` on the target series only (no covariates, no fine-tuning).

## Features and leakage

Created features:

```text
hour, dayofweek, is_weekend, hour_sin/cos, dow_sin/cos
lag_1, lag_2, lag_3, lag_6, lag_12, lag_24, lag_48, lag_168
roll_mean_* and roll_std_* with shift(1) before rolling
indoor temperatures / humidities
outdoor weather
```

Important:

- Lag and rolling features use only past target values.
- Calendar features are known in advance.
- Future indoor sensors and weather taken from the test window make a **conditional** forecast, not a fully operational one. The SARIMAX run with weather is labelled `sarimax_conditional` for that reason.

## Outputs

### Forecasts

```text
outputs/forecasts/all_forecasts.csv
outputs/forecasts/sarimax_intervals.csv
```

### Metrics

```text
outputs/metrics/model_comparison.csv
outputs/metrics/model_comparison_main.csv
outputs/metrics/stationarity_tests.csv
outputs/metrics/sarima_aic_grid.csv
outputs/metrics/xgboost_feature_importance.csv
outputs/metrics/forecast_problem.json
```

### Figures

```text
outputs/figures/ts_appliances_hourly.png
outputs/figures/seasonal_profiles.png
outputs/figures/seasonal_decomposition.png
outputs/figures/acf_pacf_level.png
outputs/figures/acf_pacf_diff.png
outputs/figures/acf_pacf_seasonal_diff.png
outputs/figures/sarima_residual_diagnostics.png
outputs/figures/sarima_forecast_intervals.png
outputs/figures/sarimax_forecast_intervals.png
outputs/figures/feature_importance.png
outputs/figures/forecast_comparison_24h.png
outputs/figures/forecast_with_context.png
outputs/figures/error_diagnostics.png
outputs/figures/metrics_comparison.png
```

## Main 24-hour results

| Model | MAE | RMSE | MASE | Bias |
|---|---:|---:|---:|---:|
| SARIMAX (conditional) | 16.0 | **21.8** | 0.30 | 1.3 |
| SARIMA | 17.9 | 23.4 | 0.33 | −4.4 |
| XGBoost (all features) | 24.0 | 36.8 | 0.45 | 6.6 |
| Chronos-Bolt | 30.2 | 42.0 | 0.57 | 17.3 |
| Weekly seasonal naive | 30.0 | 48.8 | 0.56 | −6.5 |
| Mean | 39.4 | 50.0 | 0.74 | −8.2 |
| Daily seasonal naive | 80.3 | 118.0 | 1.50 | 58.9 |
| Naive | 242.6 | 247.6 | 4.54 | 242.6 |
| Drift | 243.9 | 248.8 | 4.57 | 243.9 |

Strongest benchmark: **weekly seasonal naive**.  
Best true (target-only) model on this window: **SARIMA(0,1,6)×(1,1,1,24)**.

## Practical recommendation

Prefer **SARIMA** for operational smart-home forecasting: strong accuracy without future sensor/weather values, interpretable seasonal structure, and native prediction intervals. Use SARIMAX/XGBoost weather versions only when those covariates are themselves forecast, and treat those runs as conditional.

## Data leakage checklist

Avoid:

- using current/future `Appliances` inside lag or rolling features
- scaling on train+test before the split
- choosing the final model only from the held-out window without discussing uncertainty

Calendar features are known at the origin. Realised future indoor temperature, humidity, and weather are **not**.
