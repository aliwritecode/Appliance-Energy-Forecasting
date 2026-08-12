"""XGBoost feature-based forecasts, including recursive 24-hour prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..config import RANDOM_STATE, TARGET
from ..features import add_lag_features, add_rolling_features, add_time_features


def fit_xgboost(X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE) -> XGBRegressor:
    """
    Gradient-boosted trees on lag, rolling, calendar, and sensor features.

    Trees can mix numeric feature types without scaling. Depth is kept
    modest so the model cannot memorise individual spikes in the train set.
    """
    model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=4,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=4,
        tree_method="hist",
    )
    model.fit(X, y)
    return model


def recursive_forecast(
    model,
    history: pd.DataFrame,
    future_cov: pd.DataFrame,
    feature_cols: list[str],
    target: str = TARGET,
) -> pd.Series:
    """
    Walk forward one hour at a time for the forecast horizon.

    Lag and rolling features are rebuilt from the growing history, so
    predicted appliance use is fed back as lag_1 on the next step.
    Calendar features are computed from the timestamp. Sensor/weather
    columns are taken from `future_cov` when they are in `feature_cols`.

    If those future sensor/weather values come from the test set, the
    result is a *conditional* forecast, not a fully operational one.
    """
    work = history.copy()
    preds = []

    for ts in future_cov.index:
        row = future_cov.loc[[ts]].copy()
        if target not in row.columns:
            row[target] = np.nan
        else:
            row[target] = np.nan
        work = pd.concat([work, row])
        work = work[~work.index.duplicated(keep="last")].sort_index()

        feat = add_time_features(work)
        feat = add_lag_features(feat, target=target)
        feat = add_rolling_features(feat, target=target)
        x = feat.loc[[ts], feature_cols]
        yhat = float(model.predict(x)[0])
        work.loc[ts, target] = yhat
        preds.append(yhat)

    return pd.Series(preds, index=future_cov.index, name="xgboost")


def feature_importance_frame(model: XGBRegressor, feature_cols: list[str]) -> pd.DataFrame:
    """Gain-based importance for the fitted XGBoost model."""
    values = np.asarray(model.feature_importances_, dtype=float)
    return (
        pd.DataFrame({"feature": feature_cols, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
