"""Time, lag, rolling, sensor, and weather features for the ML models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    INDOOR_RH_COLS,
    INDOOR_TEMP_COLS,
    OUTDOOR_SENSOR_COLS,
    TARGET,
    WEATHER_COLS,
)

LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
ROLL_WINDOWS = [3, 6, 12, 24, 168]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calendar features that are known at any future timestamp.

    Sine/cosine encodings keep hour 23 close to hour 0, which a raw
    integer hour feature would not do.
    """
    out = df.copy()
    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    return out


def add_lag_features(df: pd.DataFrame, target: str = TARGET, lags=None) -> pd.DataFrame:
    """Lagged target values. shift(k) uses only information from k hours ago."""
    out = df.copy()
    lags = LAGS if lags is None else lags
    for lag in lags:
        out[f"lag_{lag}"] = out[target].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, target: str = TARGET, windows=None) -> pd.DataFrame:
    """
    Rolling mean and standard deviation of the target.

    The series is shifted by 1 before rolling so the current hour is
    never included. That is the main leakage guard for these features.
    """
    out = df.copy()
    windows = ROLL_WINDOWS if windows is None else windows
    shifted = out[target].shift(1)
    for window in windows:
        out[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        out[f"roll_std_{window}"] = shifted.rolling(window).std()
    return out


def covariate_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Named feature groups used for ablation experiments."""
    present = set(df.columns)

    def keep(cols):
        return [c for c in cols if c in present]

    lag_cols = [c for c in df.columns if c.startswith("lag_")]
    roll_cols = [c for c in df.columns if c.startswith("roll_")]
    time_cols = [
        "hour",
        "dayofweek",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
    ]
    return {
        "lag": lag_cols,
        "rolling": roll_cols,
        "time": keep(time_cols),
        "weather": keep(WEATHER_COLS + OUTDOOR_SENSOR_COLS),
        "indoor": keep(INDOOR_TEMP_COLS + INDOOR_RH_COLS),
    }


def make_supervised_table(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Full supervised table: time + lags + rolling + original covariates."""
    out = add_time_features(df)
    out = add_lag_features(out, target=target)
    out = add_rolling_features(out, target=target)
    return out.dropna()


def feature_groups_for_ablation(table: pd.DataFrame) -> dict[str, list[str]]:
    """
    Nested feature sets for Part 6 / Part 9.

    Each set is a superset of the previous one so we can see whether
    extra covariates actually help.
    """
    groups = covariate_columns(table)
    nested = {
        "lags_only": groups["lag"],
        "lags_rolling": groups["lag"] + groups["rolling"],
        "lags_rolling_time": groups["lag"] + groups["rolling"] + groups["time"],
        "lags_rolling_time_weather": (
            groups["lag"] + groups["rolling"] + groups["time"] + groups["weather"]
        ),
        "all_features": (
            groups["lag"]
            + groups["rolling"]
            + groups["time"]
            + groups["weather"]
            + groups["indoor"]
        ),
    }
    return {name: cols for name, cols in nested.items() if cols}
