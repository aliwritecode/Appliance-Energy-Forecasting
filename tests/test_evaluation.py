"""Checks for forecast length and MASE edge cases."""

import numpy as np
import pandas as pd

from appliance_energy.evaluation import evaluate_forecast, mase
from appliance_energy.models.benchmarks import all_benchmarks, naive_forecast


def test_benchmark_lengths_match_horizon():
    idx_train = pd.date_range("2016-01-01", periods=200, freq="h")
    y_train = pd.Series(np.arange(200, dtype=float), index=idx_train)
    idx_fc = pd.date_range(idx_train[-1] + pd.Timedelta(hours=1), periods=24, freq="h")
    forecasts = all_benchmarks(y_train, idx_fc)
    for name, pred in forecasts.items():
        assert len(pred) == 24, name
        assert pred.index.equals(idx_fc)


def test_mase_is_zero_for_perfect_forecast():
    y_train = pd.Series(np.ones(50, dtype=float))
    y_true = pd.Series(np.array([2.0, 3.0, 4.0]))
    y_pred = y_true.copy()
    # Constant train series makes seasonal scale 0, so use a non-constant train.
    y_train = pd.Series(np.arange(50, dtype=float))
    assert mase(y_true, y_pred, y_train, seasonality=24) == 0.0


def test_evaluate_forecast_keys():
    y_train = pd.Series(np.arange(48, dtype=float))
    y_true = pd.Series([1.0, 2.0, 3.0])
    y_pred = naive_forecast(y_train, y_true.index)
    row = evaluate_forecast("naive", y_true, y_pred, y_train)
    assert set(row) >= {"model", "MAE", "RMSE", "MASE", "Bias"}
