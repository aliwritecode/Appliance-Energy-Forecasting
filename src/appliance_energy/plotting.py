"""Figures for EDA, residual checks, forecasts, and model comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .config import DAILY_PERIOD, FIGURE_DIR, TARGET, WEEKLY_PERIOD, ensure_output_dirs

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    ensure_output_dirs()
    path = FIGURE_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_series(y: pd.Series, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index, y.values, linewidth=0.8, color="steelblue")
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    _save(fig, filename)


def plot_seasonal_profiles(y: pd.Series, filename: str = "seasonal_profiles.png") -> None:
    """Mean appliance use by hour of day and by day of week."""
    s = pd.Series(y).astype(float)
    by_hour = s.groupby(s.index.hour).mean()
    by_dow = s.groupby(s.index.dayofweek).mean()
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(by_hour.index, by_hour.values, marker="o")
    axes[0].set_title("Mean appliance use by hour of day")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Mean Appliances (Wh)")
    axes[0].set_xticks(range(0, 24, 2))

    axes[1].bar(range(7), by_dow.reindex(range(7)).values, color="steelblue")
    axes[1].set_xticks(range(7), dow_labels)
    axes[1].set_title("Mean appliance use by day of week")
    axes[1].set_xlabel("Day of week")
    axes[1].set_ylabel("Mean Appliances (Wh)")
    fig.tight_layout()
    _save(fig, filename)


def plot_decomposition(decomp, filename: str = "seasonal_decomposition.png") -> None:
    fig = decomp.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle("Additive seasonal decomposition (period = 24 hours)", y=1.01)
    fig.tight_layout()
    _save(fig, filename)


def plot_acf_pacf(y: pd.Series, lags: int, title_prefix: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(y.dropna(), lags=lags, ax=axes[0])
    plot_pacf(y.dropna(), lags=lags, ax=axes[1], method="ywm")
    axes[0].set_title(f"{title_prefix} ACF")
    axes[1].set_title(f"{title_prefix} PACF")
    fig.tight_layout()
    _save(fig, filename)


def plot_residual_diagnostics(residuals: pd.Series, filename: str = "sarima_residual_diagnostics.png") -> None:
    """ACF of residuals plus histogram/KDE of the residual distribution."""
    r = pd.Series(residuals).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(r, lags=min(72, max(10, len(r) // 4)), ax=axes[0])
    axes[0].set_title("Residual ACF")
    axes[1].hist(r, bins=40, density=True, alpha=0.7, color="steelblue", edgecolor="white")
    r.plot(kind="kde", ax=axes[1], color="black", linewidth=1.2, label="KDE")
    axes[1].set_title("Residual distribution")
    axes[1].set_xlabel("Residual (Wh)")
    axes[1].legend()
    fig.tight_layout()
    _save(fig, filename)


def plot_forecasts_24h(
    actual: pd.Series,
    forecasts: dict[str, pd.Series],
    filename: str = "forecast_comparison_24h.png",
    title: str = "24-hour appliance energy forecasts",
) -> None:
    """Overlay every model on the same 24-hour evaluation window."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(actual.index, actual.values, color="black", linewidth=2.2, label="Actual")
    for name, pred in forecasts.items():
        aligned = pd.Series(pred).reindex(actual.index)
        ax.plot(aligned.index, aligned.values, linewidth=1.4, alpha=0.9, label=name)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    _save(fig, filename)


def plot_forecast_with_intervals(
    actual: pd.Series,
    mean: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    model_name: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual.index, actual.values, color="black", linewidth=2, label="Actual")
    ax.plot(mean.index, mean.values, color="crimson", linewidth=1.6, label=model_name)
    ax.fill_between(
        mean.index,
        lower.reindex(mean.index),
        upper.reindex(mean.index),
        color="crimson",
        alpha=0.2,
        label="95% interval",
    )
    ax.set_title(f"{model_name} 24-hour forecast with 95% confidence intervals")
    ax.set_xlabel("Time")
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend()
    fig.tight_layout()
    _save(fig, filename)


def plot_error_diagnostics(
    actual: pd.Series,
    forecasts: dict[str, pd.Series],
    filename: str = "error_diagnostics.png",
) -> None:
    """Forecast errors over the 24-hour horizon for every model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, pred in forecasts.items():
        err = actual.to_numpy() - pd.Series(pred).reindex(actual.index).to_numpy()
        axes[0].plot(actual.index, err, label=name, linewidth=1.2)
        axes[1].hist(err, bins=12, alpha=0.35, label=name)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Forecast error over the 24-hour horizon")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Actual − predicted (Wh)")
    axes[0].legend(loc="best", fontsize=7)
    axes[1].set_title("Error distribution")
    axes[1].set_xlabel("Error (Wh)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, filename)


def plot_metrics_bars(metrics: pd.DataFrame, filename: str = "metrics_comparison.png") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = metrics.sort_values("RMSE")
    axes[0].barh(order["model"], order["RMSE"], color="steelblue")
    axes[0].set_xlabel("RMSE (Wh)")
    axes[0].set_title("RMSE (lower is better)")
    axes[1].barh(order["model"], order["MAE"], color="darkorange")
    axes[1].set_xlabel("MAE (Wh)")
    axes[1].set_title("MAE (lower is better)")
    fig.tight_layout()
    _save(fig, filename)


def plot_feature_importance(names, values, filename: str = "feature_importance.png", top_n: int = 20) -> None:
    order = np.argsort(values)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(names)[order], np.array(values)[order], color="steelblue")
    ax.set_title(f"XGBoost feature importance (top {top_n})")
    ax.set_xlabel("Gain")
    fig.tight_layout()
    _save(fig, filename)


def plot_context_and_forecast(
    train: pd.Series,
    actual: pd.Series,
    forecasts: dict[str, pd.Series],
    context_hours: int = 7 * 24,
    filename: str = "forecast_with_context.png",
) -> None:
    """Last week of training plus the 24-hour forecast window."""
    fig, ax = plt.subplots(figsize=(13, 5))
    ctx = train.tail(context_hours)
    ax.plot(ctx.index, ctx.values, color="grey", linewidth=1.0, label="Train (context)")
    ax.plot(actual.index, actual.values, color="black", linewidth=2.0, label="Actual (24h test)")
    for name, pred in forecasts.items():
        aligned = pd.Series(pred).reindex(actual.index)
        ax.plot(aligned.index, aligned.values, linewidth=1.3, label=name)
    ax.axvline(actual.index[0], color="black", linestyle="--", linewidth=0.8)
    ax.set_title("Training context and 24-hour forecasts")
    ax.set_xlabel("Time")
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend(loc="upper left", ncol=2, fontsize=7)
    fig.tight_layout()
    _save(fig, filename)
