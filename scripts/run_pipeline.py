"""End-to-end appliance energy forecasting pipeline (Parts 1–8)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# Allow `python scripts/run_pipeline.py` without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from appliance_energy.config import (  # noqa: E402
    FIGURE_DIR,
    FORECAST_DIR,
    HORIZON,
    METRICS_DIR,
    TARGET,
    TEST_STEPS,
    ensure_output_dirs,
)
from appliance_energy.data import load_raw_data, missing_value_report, prepare_hourly, train_test_split_series
from appliance_energy.evaluation import metrics_table
from appliance_energy.features import feature_groups_for_ablation, make_supervised_table
from appliance_energy.models.benchmarks import all_benchmarks
from appliance_energy.models.feature_models import feature_importance_frame, fit_xgboost, recursive_forecast
from appliance_energy.models.foundation import forecast_chronos
from appliance_energy.models.sarimax import (
    aic_grid_search,
    fit_from_grid,
    forecast_sarimax,
    residual_series,
)
from appliance_energy.plotting import (
    plot_acf_pacf,
    plot_context_and_forecast,
    plot_decomposition,
    plot_error_diagnostics,
    plot_feature_importance,
    plot_forecast_with_intervals,
    plot_forecasts_24h,
    plot_metrics_bars,
    plot_residual_diagnostics,
    plot_seasonal_profiles,
    plot_series,
)
from appliance_energy.stationarity import decompose_daily, stationarity_suite


def _horizon_index(test: pd.DataFrame) -> pd.Index:
    """First 24 hours of the 14-day hold-out: the evaluation window."""
    return test.index[:HORIZON]


def run_pipeline() -> None:
    ensure_output_dirs()

    # ------------------------------------------------------------------
    # Part 1. Download/load, resample, EDA, stationarity
    # ------------------------------------------------------------------
    print("=" * 70)
    print("PART 1  Data preparation, EDA, stationarity")
    print("=" * 70)

    raw = load_raw_data()
    missing_10min = missing_value_report(raw.drop(columns=["date"], errors="ignore"))
    missing_10min.to_csv(METRICS_DIR / "missing_values_10min.csv")

    hourly = prepare_hourly(raw)
    missing_hourly = missing_value_report(hourly)
    missing_hourly.to_csv(METRICS_DIR / "missing_values_hourly.csv")

    y = hourly[TARGET].astype(float)
    plot_series(
        y,
        title="Hourly appliance energy use",
        ylabel="Appliances (Wh)",
        filename="ts_appliances_hourly.png",
    )
    plot_seasonal_profiles(y)
    decomp = decompose_daily(y)
    plot_decomposition(decomp)

    # ACF/PACF on the level and on the first difference
    plot_acf_pacf(y, lags=72, title_prefix="Level", filename="acf_pacf_level.png")
    plot_acf_pacf(y.diff().dropna(), lags=72, title_prefix="First difference", filename="acf_pacf_diff.png")
    plot_acf_pacf(
        y.diff(24).dropna(),
        lags=72,
        title_prefix="Seasonal difference (lag 24)",
        filename="acf_pacf_seasonal_diff.png",
    )

    train_df, test_df = train_test_split_series(hourly, test_steps=TEST_STEPS)
    y_train = train_df[TARGET].astype(float)
    y_test_24 = test_df[TARGET].astype(float).iloc[:HORIZON]
    eval_index = _horizon_index(test_df)

    stat_table = stationarity_suite(y_train)
    stat_table.to_csv(METRICS_DIR / "stationarity_tests.csv", index=False)
    print("\nStationarity tests (training series):")
    print(stat_table.to_string(index=False))

    # ------------------------------------------------------------------
    # Part 2. Forecasting problem
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 2  Forecasting problem")
    print("=" * 70)
    problem = {
        "target": TARGET,
        "frequency": "hourly mean of 10-minute samples",
        "horizon_hours": HORIZON,
        "test_days_held_out": 14,
        "train_start": str(train_df.index.min()),
        "train_end": str(train_df.index.max()),
        "eval_start": str(eval_index.min()),
        "eval_end": str(eval_index.max()),
        "n_train": int(len(train_df)),
        "n_eval": int(len(eval_index)),
        "metrics": ["MAE", "RMSE", "MASE", "Bias"],
        "notes": (
            "The last 14 days are held out of model fitting. "
            "All models are scored on the first 24 hours of that hold-out, "
            "which is a genuine 24-hour forecast from the origin at train_end."
        ),
    }
    (METRICS_DIR / "forecast_problem.json").write_text(json.dumps(problem, indent=2))
    for key, value in problem.items():
        print(f"  {key}: {value}")

    forecasts: dict[str, pd.Series] = {}

    # ------------------------------------------------------------------
    # Part 3. Benchmarks
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 3  Benchmark forecasts (24-hour horizon)")
    print("=" * 70)
    forecasts.update(all_benchmarks(y_train, eval_index))

    def persist_forecasts():
        forecast_df = pd.DataFrame({"actual": y_test_24})
        for name, pred in forecasts.items():
            forecast_df[name] = pd.Series(pred).reindex(eval_index)
        forecast_df.to_csv(FORECAST_DIR / "all_forecasts.csv")

    persist_forecasts()

    # ------------------------------------------------------------------
    # Part 4. SARIMA with AIC grid search
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 4  SARIMA: stationarity, AIC grid, residuals, 24h forecast")
    print("=" * 70)

    grid = aic_grid_search(y_train)
    sarima_fit, order, seasonal_order = fit_from_grid(
        y_train, grid, exog=None, summary_name="sarima_summary.txt"
    )
    resid = residual_series(sarima_fit)
    plot_residual_diagnostics(resid, filename="sarima_residual_diagnostics.png")

    sarima_mean, sarima_lo, sarima_hi = forecast_sarimax(sarima_fit, eval_index, exog=None)
    forecasts["sarima"] = sarima_mean
    persist_forecasts()
    plot_forecast_with_intervals(
        actual=y_test_24,
        mean=sarima_mean,
        lower=sarima_lo,
        upper=sarima_hi,
        model_name="SARIMA",
        filename="sarima_forecast_intervals.png",
    )

    # ------------------------------------------------------------------
    # Part 5. Covariates + SARIMAX
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 5  Covariates and SARIMAX with exogenous variables")
    print("=" * 70)

    # Time features are known at the origin. Weather values from the test
    # window are *not* known in an operational forecast; using them makes
    # this a conditional forecast (see Part 9, question 5).
    from appliance_energy.features import add_time_features

    hourly_time = add_time_features(hourly)
    exog_cols = [c for c in ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "T_out", "RH_out"] if c in hourly_time.columns]
    print("SARIMAX exogenous columns:", exog_cols)
    X_train = hourly_time.loc[train_df.index, exog_cols]
    X_eval = hourly_time.loc[eval_index, exog_cols]

    sarimax_fit = fit_from_grid(
        y_train,
        grid,
        exog=X_train,
        summary_name="sarimax_exog_summary.txt",
    )[0]
    sarimax_mean, sarimax_lo, sarimax_hi = forecast_sarimax(sarimax_fit, eval_index, exog=X_eval)
    forecasts["sarimax_conditional"] = sarimax_mean
    persist_forecasts()
    plot_forecast_with_intervals(
        actual=y_test_24,
        mean=sarimax_mean,
        lower=sarimax_lo,
        upper=sarimax_hi,
        model_name="SARIMAX (time + weather)",
        filename="sarimax_forecast_intervals.png",
    )

    # ------------------------------------------------------------------
    # Part 6. Feature-based XGBoost
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 6  XGBoost with lag, rolling, time, weather, and sensor features")
    print("=" * 70)

    supervised = make_supervised_table(hourly)
    # Training rows must not include the 14-day hold-out.
    ml_train = supervised.loc[supervised.index <= train_df.index.max()]
    groups = feature_groups_for_ablation(ml_train)
    ablation_rows = []
    future_cov = hourly.loc[eval_index]

    for group_name, cols in groups.items():
        print(f"  Fitting XGBoost on feature group: {group_name} ({len(cols)} columns)")
        model = fit_xgboost(ml_train[cols], ml_train[TARGET])
        pred = recursive_forecast(
            model=model,
            history=train_df.copy(),
            future_cov=future_cov,
            feature_cols=cols,
        )
        pred.name = f"xgb_{group_name}"
        forecasts[pred.name] = pred
        ablation_rows.append({"feature_group": group_name, "n_features": len(cols)})

        if group_name == "all_features":
            imp = feature_importance_frame(model, cols)
            imp.to_csv(METRICS_DIR / "xgboost_feature_importance.csv", index=False)
            plot_feature_importance(imp["feature"], imp["importance"])
            forecasts["xgboost"] = pred.rename("xgboost")

    pd.DataFrame(ablation_rows).to_csv(METRICS_DIR / "xgboost_feature_groups.csv", index=False)
    persist_forecasts()

    # ------------------------------------------------------------------
    # Part 7. Chronos foundation model
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 7  Chronos-Bolt zero-shot foundation model")
    print("=" * 70)
    try:
        forecasts["chronos"] = forecast_chronos(y_train, eval_index)
    except Exception as exc:
        print(f"Chronos failed ({exc}). Continuing without a foundation-model forecast.")
    persist_forecasts()

    # ------------------------------------------------------------------
    # Part 8. Evaluation and comparison plots
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 8  Evaluation")
    print("=" * 70)

    # Keep a clean comparison set for the main overlay (avoid 5 xgb variants crowding).
    main_names = [
        "mean",
        "naive",
        "seasonal_naive_daily",
        "seasonal_naive_weekly",
        "drift",
        "sarima",
        "sarimax_conditional",
        "xgboost",
        "chronos",
    ]
    main_forecasts = {k: forecasts[k] for k in main_names if k in forecasts}

    comparison = metrics_table(forecasts, y_test_24, y_train)
    comparison.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    print("\nAll models (24-hour horizon):")
    print(comparison.round(3).to_string(index=False))

    main_table = metrics_table(main_forecasts, y_test_24, y_train)
    main_table.to_csv(METRICS_DIR / "model_comparison_main.csv", index=False)

    strongest_benchmark = (
        comparison[comparison["model"].isin(["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"])]
        .sort_values("RMSE")
        .iloc[0]
    )
    print(
        f"\nStrongest benchmark: {strongest_benchmark['model']} "
        f"(RMSE={strongest_benchmark['RMSE']:.3f})"
    )

    forecast_df = pd.DataFrame({"actual": y_test_24})
    for name, pred in forecasts.items():
        forecast_df[name] = pd.Series(pred).reindex(eval_index)
    forecast_df.to_csv(FORECAST_DIR / "all_forecasts.csv")

    interval_df = pd.DataFrame(
        {
            "actual": y_test_24,
            "sarima": sarima_mean,
            "sarima_lower": sarima_lo,
            "sarima_upper": sarima_hi,
            "sarimax": sarimax_mean,
            "sarimax_lower": sarimax_lo,
            "sarimax_upper": sarimax_hi,
        }
    )
    interval_df.to_csv(FORECAST_DIR / "sarimax_intervals.csv")

    plot_forecasts_24h(y_test_24, main_forecasts, filename="forecast_comparison_24h.png")
    plot_context_and_forecast(y_train, y_test_24, main_forecasts)
    plot_error_diagnostics(y_test_24, main_forecasts)
    plot_metrics_bars(main_table)

    print("\nOutputs written to:")
    print(f"  figures:   {FIGURE_DIR}")
    print(f"  forecasts: {FORECAST_DIR}")
    print(f"  metrics:   {METRICS_DIR}")


if __name__ == "__main__":
    run_pipeline()
