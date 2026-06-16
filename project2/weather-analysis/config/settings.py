"""
config/settings.py
──────────────────
Central configuration for the Weather Analysis project.
All API endpoints, default locations, and model parameters live here.
"""

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

# ── Load .env (if present) ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# ── API Endpoints ─────────────────────────────────────────────────────────────
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# ── API Keys ──────────────────────────────────────────────────────────────────
OPENWEATHER_API_KEY: str = os.getenv("OPENWEATHER_API_KEY", "")

# ── Default Location ──────────────────────────────────────────────────────────
DEFAULT_CITY: str = os.getenv("DEFAULT_CITY", "London")
DEFAULT_LAT: float = float(os.getenv("DEFAULT_LATITUDE", "51.5074"))
DEFAULT_LON: float = float(os.getenv("DEFAULT_LONGITUDE", "-0.1278"))

# ── Date Windows ─────────────────────────────────────────────────────────────
HISTORICAL_YEARS: int = int(os.getenv("HISTORICAL_YEARS", "5"))
FORECAST_DAYS: int = int(os.getenv("FORECAST_DAYS", "16"))

HISTORY_END: date = date.today() - timedelta(days=1)          # yesterday
HISTORY_START: date = HISTORY_END.replace(year=HISTORY_END.year - HISTORICAL_YEARS)

# ── Output Dirs ───────────────────────────────────────────────────────────────
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ── Open-Meteo Variable Catalogue ─────────────────────────────────────────────
OPEN_METEO_DAILY_VARS: list[str] = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "windspeed_10m_max",
    "shortwave_radiation_sum",
]

# ── Model Hyper-parameters ────────────────────────────────────────────────────
@dataclass
class LinearRegressionConfig:
    test_size: float = 0.2
    random_state: int = 42

@dataclass
class MovingAverageConfig:
    short_window: int = 7
    long_window: int = 30

@dataclass
class SARIMAConfig:
    order: tuple = (1, 1, 1)           # (p, d, q)
    seasonal_order: tuple = (1, 1, 1, 12)  # (P, D, Q, s)  — monthly seasonality

LR_CONFIG = LinearRegressionConfig()
MA_CONFIG = MovingAverageConfig()
SARIMA_CONFIG = SARIMAConfig()
