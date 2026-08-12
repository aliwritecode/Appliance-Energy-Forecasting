"""ADF/KPSS tests, ACF/PACF, differencing, and seasonal decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss

from .config import DAILY_PERIOD


def adf_test(series: pd.Series, regression: str = "c") -> dict:
    """
    Augmented Dickey-Fuller test.

    H0: the series has a unit root (non-stationary).
    Reject H0 at 5% if p-value < 0.05.
    """
    clean = pd.Series(series).dropna().astype(float)
    stat, pvalue, usedlag, nobs, crit, _ = adfuller(clean, autolag="AIC", regression=regression)
    return {
        "test": "ADF",
        "series": clean.name,
        "statistic": float(stat),
        "p_value": float(pvalue),
        "used_lag": int(usedlag),
        "nobs": int(nobs),
        "crit_1%": float(crit["1%"]),
        "crit_5%": float(crit["5%"]),
        "crit_10%": float(crit["10%"]),
        "stationary_5pct": bool(pvalue < 0.05),
    }


def kpss_test(series: pd.Series, regression: str = "c") -> dict:
    """
    KPSS test (complement to ADF).

    H0: the series is stationary.
    Reject H0 at 5% if p-value < 0.05.
    """
    clean = pd.Series(series).dropna().astype(float)
    stat, pvalue, lags, crit = kpss(clean, regression=regression, nlags="auto")
    return {
        "test": "KPSS",
        "series": clean.name,
        "statistic": float(stat),
        "p_value": float(pvalue),
        "used_lag": int(lags),
        "nobs": int(len(clean)),
        "crit_1%": float(crit["1%"]),
        "crit_5%": float(crit["5%"]),
        "crit_10%": float(crit["10%"]),
        "stationary_5pct": bool(pvalue >= 0.05),
    }


def stationarity_suite(y: pd.Series, period: int = DAILY_PERIOD) -> pd.DataFrame:
    """
    Run ADF and KPSS on the raw series, first difference, and seasonal difference.

    Using both tests avoids over-differencing: ADF can reject a unit root
    while KPSS still flags a slow level shift.
    """
    y = pd.Series(y).astype(float).rename("level")
    first_diff = y.diff().dropna().rename("first_diff")
    seasonal_diff = y.diff(period).dropna().rename(f"seasonal_diff_{period}")
    both = y.diff(period).diff().dropna().rename(f"seasonal_and_first_diff")

    rows = []
    for series in [y, first_diff, seasonal_diff, both]:
        rows.append(adf_test(series))
        try:
            rows.append(kpss_test(series))
        except Exception as exc:  # KPSS can fail on short/odd series
            rows.append(
                {
                    "test": "KPSS",
                    "series": series.name,
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "used_lag": np.nan,
                    "nobs": int(series.dropna().shape[0]),
                    "crit_1%": np.nan,
                    "crit_5%": np.nan,
                    "crit_10%": np.nan,
                    "stationary_5pct": False,
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def decompose_daily(y: pd.Series, period: int = DAILY_PERIOD, model: str = "additive"):
    """Classical seasonal decomposition with daily period 24."""
    clean = pd.Series(y).astype(float).dropna()
    return seasonal_decompose(clean, model=model, period=period, extrapolate_trend="freq")
