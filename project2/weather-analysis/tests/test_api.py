"""
tests/test_api.py
──────────────────
Unit tests for Open-Meteo and NASA POWER API clients.
Mocks HTTP so the suite runs offline.
"""

import sys
from pathlib import Path
from datetime import date, timedelta
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.open_meteo import OpenMeteoClient
from src.api.nasa_power import NASAPowerClient


# ── Fixtures ──────────────────────────────────────────────────────────────────

START = date(2023, 1, 1)
END = date(2023, 1, 31)
LAT, LON = 51.5, -0.12

MOCK_OPEN_METEO_RESPONSE = {
    "daily": {
        "time": ["2023-01-01", "2023-01-02", "2023-01-03"],
        "temperature_2m_max": [5.0, 6.1, 4.8],
        "temperature_2m_min": [1.2, 2.0, 0.5],
        "temperature_2m_mean": [3.1, 4.0, 2.7],
        "precipitation_sum": [0.0, 2.3, 0.0],
        "windspeed_10m_max": [15.0, 20.1, 12.3],
        "shortwave_radiation_sum": [1.2, 0.8, 1.5],
    }
}

MOCK_NASA_RESPONSE = {
    "properties": {
        "parameter": {
            "T2M":      {"20230101": 3.1, "20230102": 4.0, "20230103": 2.7},
            "T2M_MAX":  {"20230101": 5.0, "20230102": 6.1, "20230103": 4.8},
            "T2M_MIN":  {"20230101": 1.2, "20230102": 2.0, "20230103": 0.5},
            "PRECTOTCORR": {"20230101": 0.0, "20230102": 2.3, "20230103": 0.0},
        }
    }
}


# ── Open-Meteo tests ──────────────────────────────────────────────────────────

class TestOpenMeteoClient:
    def _mock_get(self):
        mock = MagicMock()
        mock.json.return_value = MOCK_OPEN_METEO_RESPONSE
        mock.raise_for_status.return_value = None
        return mock

    def test_fetch_historical_returns_dataframe(self):
        with patch("requests.get", return_value=self._mock_get()):
            client = OpenMeteoClient()
            df = client.fetch_historical(LAT, LON, START, END)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert "temp_mean" in df.columns
        assert "temp_max" in df.columns

    def test_fetch_historical_datetime_index(self):
        with patch("requests.get", return_value=self._mock_get()):
            client = OpenMeteoClient()
            df = client.fetch_historical(LAT, LON, START, END)

        assert isinstance(df.index, pd.DatetimeIndex)

    def test_fetch_historical_values(self):
        with patch("requests.get", return_value=self._mock_get()):
            client = OpenMeteoClient()
            df = client.fetch_historical(LAT, LON, START, END)

        assert df["temp_mean"].iloc[0] == pytest.approx(3.1)
        assert df["precipitation"].iloc[1] == pytest.approx(2.3)

    def test_missing_daily_key_raises(self):
        mock = MagicMock()
        mock.json.return_value = {}
        mock.raise_for_status.return_value = None
        with patch("requests.get", return_value=mock):
            client = OpenMeteoClient()
            with pytest.raises(ValueError, match="Unexpected"):
                client.fetch_historical(LAT, LON, START, END)


# ── NASA POWER tests ──────────────────────────────────────────────────────────

class TestNASAPowerClient:
    def _mock_get(self):
        mock = MagicMock()
        mock.json.return_value = MOCK_NASA_RESPONSE
        mock.raise_for_status.return_value = None
        return mock

    def test_fetch_historical_returns_dataframe(self):
        with patch("requests.get", return_value=self._mock_get()):
            client = NASAPowerClient()
            df = client.fetch_historical(LAT, LON, START, END)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    def test_column_renaming(self):
        with patch("requests.get", return_value=self._mock_get()):
            client = NASAPowerClient()
            df = client.fetch_historical(LAT, LON, START, END)

        assert "temp_mean" in df.columns
        assert "temp_max" in df.columns
        assert "precipitation" in df.columns

    def test_missing_value_replaced(self):
        """NASA uses -999 for missing; verify it becomes NaN."""
        resp = {
            "properties": {
                "parameter": {
                    "T2M": {"20230101": -999.0, "20230102": 4.0}
                }
            }
        }
        mock = MagicMock()
        mock.json.return_value = resp
        mock.raise_for_status.return_value = None

        with patch("requests.get", return_value=mock):
            client = NASAPowerClient()
            df = client.fetch_historical(LAT, LON, START, END)

        import math
        assert math.isnan(df["temp_mean"].iloc[0])
