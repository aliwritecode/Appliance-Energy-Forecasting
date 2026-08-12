"""Processed target series should have no missing values."""

from appliance_energy.data import load_raw_data, prepare_hourly
from appliance_energy.config import TARGET


def test_hourly_target_has_no_missing_values():
    hourly = prepare_hourly(load_raw_data())
    assert hourly[TARGET].isna().sum() == 0
    assert hourly.index.freq is not None
    assert len(hourly) > 24 * 14
