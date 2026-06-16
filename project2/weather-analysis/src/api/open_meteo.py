"""
src/api/open_meteo.py
──────────────────────
Client for the Open-Meteo API.

Open-Meteo is completely free (no API key required).

  Historical archive : https://archive-api.open-meteo.com/v1/archive
  16-day forecast    : https://api.open-meteo.com/v1/forecast

Docs: https://open-meteo.com/en/docs
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from config.settings import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_DAILY_VARS,
    FORECAST_DAYS,
)

log = logging.getLogger(__name__)


class OpenMeteoClient:
    """Thin wrapper around the Open-Meteo REST API."""

    TIMEOUT = 30  # seconds

    # ── Historical Data ───────────────────────────────────────────────────────

    def fetch_historical(
        self,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
        variables: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fetch daily historical weather data from the Open-Meteo archive.

        Returns
        -------
        pd.DataFrame  index=DatetimeIndex, columns=variables
        """
        if variables is None:
            variables = OPEN_METEO_DAILY_VARS

        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": ",".join(variables),
            "timezone": "auto",
        }

        log.info("Fetching historical data %s → %s", start_date, end_date)
        raw = self._get(OPEN_METEO_ARCHIVE_URL, params)
        return self._daily_to_df(raw)

    # ── Forecast Data ─────────────────────────────────────────────────────────

    def fetch_forecast(
        self,
        lat: float,
        lon: float,
        forecast_days: int = FORECAST_DAYS,
        variables: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fetch Open-Meteo's 16-day free forecast.

        Returns
        -------
        pd.DataFrame  index=DatetimeIndex, columns=variables
        """
        if variables is None:
            variables = OPEN_METEO_DAILY_VARS

        params = {
            "latitude": lat,
            "longitude": lon,
            "forecast_days": min(forecast_days, 16),
            "daily": ",".join(variables),
            "timezone": "auto",
        }

        log.info("Fetching %d-day forecast", forecast_days)
        raw = self._get(OPEN_METEO_FORECAST_URL, params)
        return self._daily_to_df(raw)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _daily_to_df(raw: dict) -> pd.DataFrame:
        """Convert the API JSON response into a tidy DataFrame."""
        daily = raw.get("daily", {})
        if not daily or "time" not in daily:
            raise ValueError("Unexpected Open-Meteo response structure.")

        df = pd.DataFrame(daily)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")
        df.index.name = "date"

        # Rename for readability
        rename = {
            "temperature_2m_max": "temp_max",
            "temperature_2m_min": "temp_min",
            "temperature_2m_mean": "temp_mean",
            "precipitation_sum": "precipitation",
            "windspeed_10m_max": "wind_max",
            "shortwave_radiation_sum": "solar_radiation",
        }
        df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)

        log.info("Loaded %d rows × %d cols from Open-Meteo", len(df), len(df.columns))
        return df

    def _get(self, url: str, params: dict) -> dict:
        """Perform a GET request and return parsed JSON."""
        resp = requests.get(url, params=params, timeout=self.TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            raise RuntimeError(f"Open-Meteo error: {data['reason']}")
        return data
