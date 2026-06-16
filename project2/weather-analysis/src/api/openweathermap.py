"""
src/api/openweathermap.py
──────────────────────────
Client for the OpenWeatherMap (OWM) API.

Free tier gives you:
  • Current conditions
  • 5-day / 3-hour forecast  (≈40 data points)

Sign up at https://openweathermap.org/api — the free plan is enough here.
Set OPENWEATHER_API_KEY in your .env file.

Docs: https://openweathermap.org/api/one-call-3
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd
import requests

from config.settings import (
    OPENWEATHER_API_KEY,
    OPENWEATHER_CURRENT_URL,
    OPENWEATHER_FORECAST_URL,
)

log = logging.getLogger(__name__)


class OpenWeatherMapClient:
    """Wrapper around OpenWeatherMap's free REST API."""

    TIMEOUT = 20

    def __init__(self, api_key: str = OPENWEATHER_API_KEY):
        if not api_key:
            raise ValueError(
                "OPENWEATHER_API_KEY is empty. "
                "Set it in your .env file or pass it directly."
            )
        self._key = api_key

    # ── Current Conditions ────────────────────────────────────────────────────

    def current_conditions(self, city: str | None = None, lat: float | None = None, lon: float | None = None) -> dict:
        """
        Return raw current-conditions JSON for a city or lat/lon.

        Example keys: temp, feels_like, humidity, wind_speed, description
        """
        params = self._location_params(city, lat, lon)
        params["units"] = "metric"
        raw = self._get(OPENWEATHER_CURRENT_URL, params)

        return {
            "city": raw["name"],
            "country": raw["sys"]["country"],
            "temp_c": raw["main"]["temp"],
            "feels_like_c": raw["main"]["feels_like"],
            "humidity_pct": raw["main"]["humidity"],
            "wind_speed_ms": raw["wind"]["speed"],
            "description": raw["weather"][0]["description"].title(),
            "fetched_at": datetime.utcnow().isoformat(),
        }

    # ── 5-Day Forecast ────────────────────────────────────────────────────────

    def fetch_forecast_5day(
        self,
        city: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> pd.DataFrame:
        """
        Fetch the 5-day / 3-hour forecast and return as a DataFrame.

        Returns
        -------
        pd.DataFrame  index=DatetimeIndex (3-hourly),
                      columns=[temp, feels_like, humidity, wind_speed, description]
        """
        params = self._location_params(city, lat, lon)
        params["units"] = "metric"
        raw = self._get(OPENWEATHER_FORECAST_URL, params)

        rows = []
        for item in raw["list"]:
            rows.append({
                "datetime": pd.to_datetime(item["dt"], unit="s"),
                "temp": item["main"]["temp"],
                "feels_like": item["main"]["feels_like"],
                "temp_min": item["main"]["temp_min"],
                "temp_max": item["main"]["temp_max"],
                "humidity": item["main"]["humidity"],
                "wind_speed": item["wind"]["speed"],
                "description": item["weather"][0]["description"],
                "precipitation": item.get("rain", {}).get("3h", 0.0),
            })

        df = pd.DataFrame(rows).set_index("datetime")
        df.index.name = "date"

        # Resample to daily means for consistent usage across the project
        daily = df[["temp", "feels_like", "humidity", "wind_speed", "precipitation"]].resample("D").agg(
            temp_mean=("temp", "mean"),
            temp_min=("temp", "min"),
            temp_max=("temp", "max"),
            humidity=("humidity", "mean"),
            wind_max=("wind_speed", "max"),
            precipitation=("precipitation", "sum"),
        )

        log.info("OWM 5-day forecast: %d days loaded", len(daily))
        return daily

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _location_params(city: str | None, lat: float | None, lon: float | None) -> dict:
        if city:
            return {"q": city, "appid": OPENWEATHER_API_KEY}
        if lat is not None and lon is not None:
            return {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY}
        raise ValueError("Provide either `city` or (`lat`, `lon`).")

    def _get(self, url: str, params: dict) -> dict:
        params["appid"] = self._key
        resp = requests.get(url, params=params, timeout=self.TIMEOUT)
        resp.raise_for_status()
        return resp.json()
