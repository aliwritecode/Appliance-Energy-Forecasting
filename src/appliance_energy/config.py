"""Project paths, modelling constants, and random seeds."""

from pathlib import Path

RANDOM_STATE = 42

# src/appliance_energy/config.py -> project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "model_objects"

LOCAL_CSV = PROJECT_ROOT / "energydata_complete.csv"
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00374/energydata_complete.csv"
)

TARGET = "Appliances"
FREQ = "h"

# Hourly series: 24 hours = 1 day, 168 hours = 1 week
DAILY_PERIOD = 24
WEEKLY_PERIOD = 168
HORIZON = 24
TEST_DAYS = 14
TEST_STEPS = TEST_DAYS * DAILY_PERIOD

# Random variables in the UCI file must not be used as covariates
DROP_COLUMNS = ["rv1", "rv2"]

# Indoor sensors (rooms 1-9). T6/RH_6 sit outside the building.
INDOOR_TEMP_COLS = [f"T{i}" for i in range(1, 10) if i != 6]
INDOOR_RH_COLS = [f"RH_{i}" for i in range(1, 10) if i != 6]
OUTDOOR_SENSOR_COLS = ["T6", "RH_6"]
WEATHER_COLS = [
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
]

# SARIMA AIC search. Assignment requires p in [0, 6], d in [0, 2], q in [0, 6].
SARIMA_P = range(0, 7)
SARIMA_D = range(0, 3)
SARIMA_Q = range(0, 7)
# Daily seasonality is fixed after EDA; a full (P,D,Q) grid is too expensive.
SARIMA_SEASONAL_ORDER = (1, 1, 1, DAILY_PERIOD)
# Use the most recent weeks of training data for the AIC loop, then refit.
SARIMA_SEARCH_HOURS = 21 * DAILY_PERIOD
SARIMA_MAXITER = 40

# Chronos context window (model-dependent; 512 is safe for Chronos-T5).
CHRONOS_CONTEXT = 512
CHRONOS_MODEL_ID = "amazon/chronos-bolt-tiny"


def ensure_output_dirs() -> None:
    """Create data and output folders if they do not already exist."""
    for path in [
        DATA_RAW,
        DATA_PROCESSED,
        FIGURE_DIR,
        FORECAST_DIR,
        METRICS_DIR,
        MODEL_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
