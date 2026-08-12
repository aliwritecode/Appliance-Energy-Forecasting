"""SARIMA/SARIMAX fitting, AIC grid search, residual checks, and forecasts."""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tqdm import tqdm

from ..config import (
    HORIZON,
    METRICS_DIR,
    MODEL_DIR,
    SARIMA_D,
    SARIMA_MAXITER,
    SARIMA_P,
    SARIMA_Q,
    SARIMA_SEARCH_HOURS,
    SARIMA_SEASONAL_ORDER,
    ensure_output_dirs,
)


def _fit_one(y, order, seasonal_order, exog=None, maxiter=SARIMA_MAXITER):
    """Fit a single SARIMAX specification. Returns the result or None on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                y,
                exog=exog,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False, maxiter=maxiter, method="lbfgs")
        if not np.isfinite(fit.aic):
            return None
        return fit
    except Exception:
        return None


def aic_grid_search(
    y_train: pd.Series,
    seasonal_order=SARIMA_SEASONAL_ORDER,
    search_hours: int = SARIMA_SEARCH_HOURS,
    cache_name: str = "sarima_aic_grid.csv",
) -> pd.DataFrame:
    """
    Loop over p in [0, 6], d in [0, 2], q in [0, 6] and rank models by AIC.

    The search uses the most recent `search_hours` of training data so the
    147-model loop finishes in reasonable time. The winning order is then
    refit on the full training series in `fit_best_sarima`.
    """
    ensure_output_dirs()
    cache_path = METRICS_DIR / cache_name

    y_search = y_train.astype(float).iloc[-search_hours:]
    combos = list(product(SARIMA_P, SARIMA_D, SARIMA_Q))

    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        done = set(zip(cached["p"], cached["d"], cached["q"]))
        print(f"Resuming AIC search from {cache_path} ({len(done)} / {len(combos)} done)")
        rows = cached.to_dict("records")
    else:
        done = set()
        rows = []

    remaining = [c for c in combos if c not in done]
    for p, d, q in tqdm(remaining, desc="SARIMA AIC grid"):
        fit = _fit_one(y_search, (p, d, q), seasonal_order)
        rows.append(
            {
                "p": p,
                "d": d,
                "q": q,
                "P": seasonal_order[0],
                "D": seasonal_order[1],
                "Q": seasonal_order[2],
                "s": seasonal_order[3],
                "aic": float(fit.aic) if fit is not None else np.nan,
                "bic": float(fit.bic) if fit is not None else np.nan,
                "ok": fit is not None,
            }
        )
        pd.DataFrame(rows).to_csv(cache_path, index=False)

    grid = pd.DataFrame(rows).sort_values("aic", na_position="last").reset_index(drop=True)
    grid.to_csv(cache_path, index=False)
    print(f"Saved AIC grid to {cache_path}")
    print("Best AIC models:")
    print(grid.head(5).to_string(index=False))
    return grid


def best_order_from_grid(grid: pd.DataFrame) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    """Return ((p,d,q), (P,D,Q,s)) for the lowest finite AIC."""
    valid = grid.dropna(subset=["aic"])
    if valid.empty:
        raise RuntimeError("AIC grid search produced no valid models.")
    row = valid.iloc[0]
    order = (int(row["p"]), int(row["d"]), int(row["q"]))
    seasonal = (int(row["P"]), int(row["D"]), int(row["Q"]), int(row["s"]))
    return order, seasonal


def fit_sarimax(y_train: pd.Series, order, seasonal_order, exog=None, summary_name: str = "sarimax_summary.txt"):
    """Refit the selected specification on the full training series."""
    fit = _fit_one(y_train.astype(float), order, seasonal_order, exog=exog, maxiter=200)
    if fit is None:
        raise RuntimeError(f"Failed to refit SARIMAX{order}x{seasonal_order} on the full training set.")
    ensure_output_dirs()
    summary_path = MODEL_DIR / summary_name
    summary_path.write_text(str(fit.summary()))
    print(f"Saved model summary to {summary_path}")
    print(f"Selected SARIMAX{order}x{seasonal_order}  AIC={fit.aic:.1f}")
    return fit


def fit_from_grid(y_train: pd.Series, grid: pd.DataFrame, exog=None, top_n: int = 5, summary_name: str = "sarimax_summary.txt"):
    """Try the best AIC orders until one refits successfully on the full train set."""
    valid = grid.dropna(subset=["aic"])
    last_error = None
    for _, row in valid.head(top_n).iterrows():
        order = (int(row["p"]), int(row["d"]), int(row["q"]))
        seasonal = (int(row["P"]), int(row["D"]), int(row["Q"]), int(row["s"]))
        try:
            fit = fit_sarimax(y_train, order, seasonal, exog=exog, summary_name=summary_name)
            return fit, order, seasonal
        except Exception as exc:
            last_error = exc
            print(f"Refit failed for {order}x{seasonal}: {exc}")
    raise RuntimeError(f"Could not refit any of the top {top_n} AIC models. Last error: {last_error}")


def forecast_sarimax(fit, index: pd.Index, exog=None, alpha: float = 0.05):
    """
    Multi-step forecast with confidence intervals.

    Returns (mean, lower, upper) aligned to `index`.
    """
    fc = fit.get_forecast(steps=len(index), exog=exog)
    mean = pd.Series(fc.predicted_mean.to_numpy(), index=index, name="sarimax")
    ci = fc.conf_int(alpha=alpha)
    lower = pd.Series(ci.iloc[:, 0].to_numpy(), index=index, name="lower")
    upper = pd.Series(ci.iloc[:, 1].to_numpy(), index=index, name="upper")
    return mean, lower, upper


def residual_series(fit) -> pd.Series:
    """In-sample residuals for ACF and distribution plots."""
    resid = pd.Series(fit.resid, name="residual")
    return resid.replace([np.inf, -np.inf], np.nan).dropna()
