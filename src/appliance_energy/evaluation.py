"""Accuracy metrics used for every model comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import DAILY_PERIOD


def rmse(y_true, y_pred) -> float:
    """Root mean squared error. Penalises large misses more than MAE."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mase(y_true, y_pred, y_train, seasonality: int = DAILY_PERIOD) -> float:
    """
    Mean absolute scaled error (Hyndman & Koehler).

    Scale is the in-sample seasonal naive MAE, so MASE < 1 means the
    forecast beats a daily seasonal naive model on the training period.
    """
    y_train = pd.Series(y_train).astype(float)
    if len(y_train) <= seasonality:
        return float("nan")

    scale = np.mean(
        np.abs(y_train.iloc[seasonality:].to_numpy() - y_train.iloc[:-seasonality].to_numpy())
    )
    if scale == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / scale)


def evaluate_forecast(name: str, y_true, y_pred, y_train) -> dict:
    """Return MAE, RMSE, MASE, and mean bias for one aligned forecast."""
    y_true = pd.Series(y_true).astype(float)
    y_pred = pd.Series(y_pred, index=y_true.index).astype(float)
    valid = y_true.notna() & y_pred.notna()
    yt = y_true.loc[valid]
    yp = y_pred.loc[valid]
    return {
        "model": name,
        "MAE": mean_absolute_error(yt, yp),
        "RMSE": rmse(yt, yp),
        "MASE": mase(yt, yp, y_train, seasonality=DAILY_PERIOD),
        "Bias": float(np.mean(yp.to_numpy() - yt.to_numpy())),
        "n": int(valid.sum()),
    }


def metrics_table(forecasts: dict, y_true: pd.Series, y_train: pd.Series) -> pd.DataFrame:
    """Build a comparison table sorted by RMSE (lower is better)."""
    rows = [
        evaluate_forecast(name, y_true, pred, y_train)
        for name, pred in forecasts.items()
    ]
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
