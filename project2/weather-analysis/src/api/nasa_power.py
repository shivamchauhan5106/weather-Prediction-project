"""
src/api/nasa_power.py
──────────────────────
Client for the NASA POWER (Prediction Of Worldwide Energy Resources) API.

Completely free — no API key required.
Provides daily climate data going back to 1981.

Docs  : https://power.larc.nasa.gov/docs/services/api/
Portal: https://power.larc.nasa.gov/data-access-viewer/
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from config.settings import NASA_POWER_URL

log = logging.getLogger(__name__)

# Parameters we care about (NASA POWER parameter names)
NASA_PARAMS = [
    "T2M",       # Temperature at 2 metres (°C)
    "T2M_MAX",   # Daily max temperature (°C)
    "T2M_MIN",   # Daily min temperature (°C)
    "PRECTOTCORR",  # Precipitation (mm/day)
    "WS10M",     # Wind speed at 10 m (m/s)
    "ALLSKY_SFC_SW_DWN",  # Solar radiation (MJ/m²/day)
    "RH2M",      # Relative humidity at 2 m (%)
]


class NASAPowerClient:
    """Fetch long-horizon historical climate data from NASA POWER."""

    TIMEOUT = 60  # NASA can be slow on large windows

    def fetch_historical(
        self,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
        parameters: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fetch daily data from NASA POWER for a lat/lon point.

        Parameters
        ----------
        lat, lon       : Geographic coordinates
        start_date     : First day of the window (min 1981-01-01)
        end_date       : Last day of the window
        parameters     : NASA POWER parameter codes (defaults to NASA_PARAMS)

        Returns
        -------
        pd.DataFrame   index=DatetimeIndex, columns matching the parameter codes
                       (renamed to human-friendly names).
        """
        if parameters is None:
            parameters = NASA_PARAMS

        params = {
            "parameters": ",".join(parameters),
            "community": "RE",           # Renewable Energy community
            "longitude": lon,
            "latitude": lat,
            "start": start_date.strftime("%Y%m%d"),
            "end": end_date.strftime("%Y%m%d"),
            "format": "JSON",
        }

        log.info("Fetching NASA POWER data %s → %s", start_date, end_date)
        resp = requests.get(NASA_POWER_URL, params=params, timeout=self.TIMEOUT)
        resp.raise_for_status()
        raw = resp.json()

        return self._parse_response(raw)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_response(raw: dict) -> pd.DataFrame:
        """Unpack nested NASA POWER JSON into a tidy DataFrame."""
        try:
            properties = raw["properties"]["parameter"]
        except KeyError as exc:
            raise ValueError(f"Unexpected NASA POWER response: {exc}") from exc

        # Each key is a parameter code; each value is {YYYYMMDD: value}
        frames: dict[str, pd.Series] = {}
        for param_code, daily_dict in properties.items():
            series = pd.Series(daily_dict, name=param_code)
            series.index = pd.to_datetime(series.index, format="%Y%m%d")
            # NASA fills missing values with -999; replace with NaN
            frames[param_code] = series.replace(-999.0, float("nan"))

        df = pd.DataFrame(frames)
        df.index.name = "date"
        df.sort_index(inplace=True)

        # Friendly column rename
        rename = {
            "T2M": "temp_mean",
            "T2M_MAX": "temp_max",
            "T2M_MIN": "temp_min",
            "PRECTOTCORR": "precipitation",
            "WS10M": "wind_speed",
            "ALLSKY_SFC_SW_DWN": "solar_radiation",
            "RH2M": "humidity",
        }
        df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)

        log.info("NASA POWER: %d rows × %d cols loaded", len(df), len(df.columns))
        return df
