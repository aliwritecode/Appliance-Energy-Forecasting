"""Checks that lag features never look into the future."""

import numpy as np
import pandas as pd

from appliance_energy.features import add_lag_features, add_rolling_features


def test_lag_features_use_only_past_values():
    idx = pd.date_range("2016-01-01", periods=5, freq="h")
    df = pd.DataFrame({"Appliances": [10.0, 20.0, 30.0, 40.0, 50.0]}, index=idx)
    out = add_lag_features(df, lags=[1, 2])

    assert np.isnan(out["lag_1"].iloc[0])
    assert out["lag_1"].iloc[1] == 10.0
    assert out["lag_1"].iloc[2] == 20.0
    assert out["lag_2"].iloc[2] == 10.0
    # Current target is never copied into a lag of 0.
    assert not (out["lag_1"] == out["Appliances"]).any()


def test_rolling_features_are_shifted():
    idx = pd.date_range("2016-01-01", periods=6, freq="h")
    df = pd.DataFrame({"Appliances": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, index=idx)
    out = add_rolling_features(df, windows=[3])

    # First usable rolling mean uses values [1, 2, 3] and sits at t=4 (index 3)
    # because of the extra shift(1).
    assert np.isnan(out["roll_mean_3"].iloc[2])
    assert abs(out["roll_mean_3"].iloc[3] - 2.0) < 1e-9
