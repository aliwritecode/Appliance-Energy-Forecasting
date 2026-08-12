"""Load, clean, resample, and split the Appliances Energy Prediction data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    DATA_PROCESSED,
    DATA_RAW,
    DROP_COLUMNS,
    FREQ,
    LOCAL_CSV,
    TARGET,
    TEST_STEPS,
    UCI_URL,
    ensure_output_dirs,
)


def load_raw_data(csv_path: Path | None = None) -> pd.DataFrame:
    """
    Load the original 10-minute UCI CSV.

    Prefers the local copy in the project root so the pipeline runs offline.
    Falls back to the public UCI URL if the local file is missing.
    """
    ensure_output_dirs()
    path = Path(csv_path) if csv_path is not None else LOCAL_CSV

    if path.exists():
        print(f"Loading local CSV: {path}")
        df = pd.read_csv(path)
    else:
        print(f"Local CSV not found. Downloading from UCI:\n{UCI_URL}")
        df = pd.read_csv(UCI_URL)
        raw_copy = DATA_RAW / "energydata_complete.csv"
        df.to_csv(raw_copy, index=False)
        print(f"Saved a raw copy to {raw_copy}")

    return df


def prepare_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse timestamps, check missing values, and bin 10-minute samples to hourly means.

    Hourly aggregation is used because:
    - a 24-hour forecast is 24 steps instead of 144
    - daily seasonality has period 24, which SARIMA can handle
    - sensor noise is reduced by averaging six 10-minute readings
    """
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    if "date" not in out.columns:
        raise ValueError("Expected a 'date' column in the raw file.")

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).set_index("date").sort_index()

    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    drop_cols = [c for c in DROP_COLUMNS if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    missing_10min = out.isna().sum()
    print("\nMissing values at 10-minute resolution:")
    print(missing_10min[missing_10min > 0] if missing_10min.sum() else "None")

    # Regular 10-minute grid: any gaps would show up as missing timestamps.
    inferred = pd.infer_freq(out.index)
    print(f"Inferred 10-minute frequency: {inferred}")
    print(f"10-minute range: {out.index.min()} to {out.index.max()}")
    print(f"10-minute rows: {len(out)}")

    hourly = out.resample(FREQ).mean()

    missing_hourly = hourly.isna().sum()
    print("\nMissing values after hourly resample (before interpolation):")
    print(missing_hourly[missing_hourly > 0] if missing_hourly.sum() else "None")

    if hourly.isna().any().any():
        hourly = hourly.interpolate(method="time")
        hourly = hourly.ffill().bfill()

    hourly = hourly.dropna(subset=[TARGET])
    hourly = hourly.asfreq(FREQ)
    if hourly.isna().any().any():
        hourly = hourly.interpolate(method="time").ffill().bfill()

    print(f"Hourly range: {hourly.index.min()} to {hourly.index.max()}")
    print(f"Hourly rows: {len(hourly)}")
    print(f"Remaining missing cells: {int(hourly.isna().sum().sum())}")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(DATA_PROCESSED / "appliance_hourly.csv")
    return hourly


def train_test_split_series(hourly: pd.DataFrame, test_steps: int = TEST_STEPS):
    """
    Hold out the final `test_steps` hours.

    The forecasting origin is the last timestamp in the training set.
    The 24-hour evaluation window is the first 24 hours of the test set.
    The remaining test days are unused for fitting, which matches the
    'last 14 days as test period' requirement.
    """
    if len(hourly) <= test_steps:
        raise ValueError("Not enough rows for the requested test period.")

    train = hourly.iloc[:-test_steps]
    test = hourly.iloc[-test_steps:]
    return train, test


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact missing-value summary for the report tables."""
    n = len(df)
    counts = df.isna().sum()
    report = pd.DataFrame(
        {
            "n_missing": counts,
            "pct_missing": (100 * counts / n).round(3),
        }
    )
    return report.sort_values("n_missing", ascending=False)
