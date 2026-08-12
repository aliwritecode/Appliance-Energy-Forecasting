"""Lecture-1 benchmark forecasts: mean, naive, seasonal naive, and drift."""

from __future__ import annotations

import pandas as pd

from ..config import DAILY_PERIOD, WEEKLY_PERIOD


def mean_forecast(y_train: pd.Series, index: pd.Index) -> pd.Series:
    """Forecast every future hour as the training-set mean."""
    return pd.Series(float(y_train.mean()), index=index, name="mean")


def naive_forecast(y_train: pd.Series, index: pd.Index) -> pd.Series:
    """Random-walk / last-value forecast: repeat the most recent observation."""
    return pd.Series(float(y_train.iloc[-1]), index=index, name="naive")


def seasonal_naive_forecast(
    y_train: pd.Series,
    index: pd.Index,
    seasonality: int,
    name: str | None = None,
) -> pd.Series:
    """
    Repeat the value from `seasonality` steps ago, feeding predictions
    back into the history so the forecast can extend beyond one season.
    """
    history = list(y_train.astype(float).to_numpy())
    values = []
    for _ in range(len(index)):
        values.append(history[-seasonality])
        history.append(values[-1])
    label = name or f"seasonal_naive_{seasonality}"
    return pd.Series(values, index=index, name=label)


def daily_seasonal_naive(y_train: pd.Series, index: pd.Index) -> pd.Series:
    """Same hour yesterday (lag 24 on hourly data)."""
    return seasonal_naive_forecast(
        y_train, index, seasonality=DAILY_PERIOD, name="seasonal_naive_daily"
    )


def weekly_seasonal_naive(y_train: pd.Series, index: pd.Index) -> pd.Series:
    """Same hour last week (lag 168 on hourly data)."""
    return seasonal_naive_forecast(
        y_train, index, seasonality=WEEKLY_PERIOD, name="seasonal_naive_weekly"
    )


def drift_forecast(y_train: pd.Series, index: pd.Index) -> pd.Series:
    """
    Naive forecast plus a constant slope from the first to last training point.

    If the series has little long-term trend, drift is almost identical to naive.
    """
    n = len(y_train)
    slope = (float(y_train.iloc[-1]) - float(y_train.iloc[0])) / (n - 1)
    last = float(y_train.iloc[-1])
    values = [last + slope * step for step in range(1, len(index) + 1)]
    return pd.Series(values, index=index, name="drift")


def all_benchmarks(y_train: pd.Series, index: pd.Index) -> dict[str, pd.Series]:
    """Return every required benchmark on the same forecast index."""
    return {
        "mean": mean_forecast(y_train, index),
        "naive": naive_forecast(y_train, index),
        "seasonal_naive_daily": daily_seasonal_naive(y_train, index),
        "seasonal_naive_weekly": weekly_seasonal_naive(y_train, index),
        "drift": drift_forecast(y_train, index),
    }
