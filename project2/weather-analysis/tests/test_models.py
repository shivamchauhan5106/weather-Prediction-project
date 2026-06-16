"""
tests/test_models.py
──────────────────────
Unit tests for the three forecasting models.
Uses synthetic data so no API calls are needed.
"""

import sys
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.preprocessor import WeatherPreprocessor
from src.models.linear_regression import TemperatureLinearModel
from src.models.moving_average import MovingAverageModel
from src.models.sarima import SARIMAModel


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_synthetic_df(n_days: int = 730, seed: int = 42) -> pd.DataFrame:
    """2 years of synthetic daily temperature (°C) with seasonal pattern."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n_days, freq="D")
    doy = np.arange(n_days)

    # Seasonal: amplitude 10°C, mean 12°C, trend +0.01°C/day, noise
    temp = (
        12
        + 10 * np.sin(2 * np.pi * doy / 365.25 - np.pi / 2)
        + 0.01 * doy
        + rng.normal(0, 1.5, n_days)
    )
    precip = rng.exponential(1.5, n_days)

    df = pd.DataFrame(
        {"temp_mean": temp, "temp_max": temp + 3, "temp_min": temp - 3, "precipitation": precip},
        index=idx,
    )
    df.index.name = "date"
    return df


@pytest.fixture
def raw_df():
    return make_synthetic_df()


@pytest.fixture
def processed_df(raw_df):
    proc = WeatherPreprocessor()
    return proc.run(raw_df)


# ── Preprocessor ─────────────────────────────────────────────────────────────

class TestPreprocessor:
    def test_adds_time_features(self, raw_df):
        df = WeatherPreprocessor().run(raw_df)
        for col in ("month", "year", "day_of_year", "season", "month_sin", "month_cos"):
            assert col in df.columns, f"Missing column: {col}"

    def test_adds_lag_features(self, raw_df):
        df = WeatherPreprocessor().run(raw_df)
        assert "temp_lag_7d" in df.columns

    def test_no_all_nan_columns(self, raw_df):
        df = WeatherPreprocessor().run(raw_df)
        assert not df.isna().all(axis=0).any()


# ── Linear Regression ────────────────────────────────────────────────────────

class TestLinearRegression:
    def test_fit_returns_self(self, processed_df):
        model = TemperatureLinearModel()
        result = model.fit(processed_df)
        assert result is model

    def test_metrics_populated(self, processed_df):
        model = TemperatureLinearModel()
        model.fit(processed_df)
        assert "mae" in model.metrics_
        assert "r2" in model.metrics_
        assert model.metrics_["r2"] > 0.5, "R² should be reasonable on synthetic data"

    def test_forecast_shape(self, processed_df):
        model = TemperatureLinearModel()
        model.fit(processed_df)
        fc = model.forecast(date(2024, 6, 1), n_days=30)
        assert len(fc) == 30
        assert "temp_predicted" in fc.columns
        assert "lower_ci" in fc.columns
        assert "upper_ci" in fc.columns

    def test_confidence_interval_order(self, processed_df):
        model = TemperatureLinearModel()
        model.fit(processed_df)
        fc = model.forecast(date(2024, 6, 1), n_days=7)
        assert (fc["lower_ci"] <= fc["temp_predicted"]).all()
        assert (fc["temp_predicted"] <= fc["upper_ci"]).all()


# ── Moving Average ────────────────────────────────────────────────────────────

class TestMovingAverage:
    def test_sma_length(self, raw_df):
        ma = MovingAverageModel()
        ma.fit(raw_df)
        sma = ma.sma()
        assert len(sma) == len(raw_df.dropna(subset=["temp_mean"]))

    def test_ema_no_nan(self, raw_df):
        ma = MovingAverageModel()
        ma.fit(raw_df)
        assert ma.ema().isna().sum() == 0

    def test_forecast_returns_df(self, raw_df):
        ma = MovingAverageModel()
        ma.fit(raw_df)
        fc = ma.forecast(n_days=14)
        assert isinstance(fc, pd.DataFrame)
        assert len(fc) == 14

    def test_forecast_requires_fit(self):
        ma = MovingAverageModel()
        with pytest.raises(RuntimeError):
            ma.forecast()


# ── SARIMA ────────────────────────────────────────────────────────────────────

class TestSARIMA:
    def test_fit_stores_aic(self, processed_df):
        sarima = SARIMAModel(order=(1, 0, 1), seasonal_order=(0, 1, 0, 12))
        sarima.fit(processed_df)
        assert sarima.aic_ is not None

    def test_forecast_length(self, processed_df):
        sarima = SARIMAModel(order=(1, 0, 1), seasonal_order=(0, 1, 0, 12))
        sarima.fit(processed_df)
        fc = sarima.forecast(n_months=6)
        assert len(fc) == 6

    def test_forecast_columns(self, processed_df):
        sarima = SARIMAModel(order=(1, 0, 1), seasonal_order=(0, 1, 0, 12))
        sarima.fit(processed_df)
        fc = sarima.forecast(n_months=3)
        for col in ("temp_predicted", "lower_ci", "upper_ci"):
            assert col in fc.columns

    def test_fitted_values(self, processed_df):
        sarima = SARIMAModel(order=(1, 0, 1), seasonal_order=(0, 1, 0, 12))
        sarima.fit(processed_df)
        fv = sarima.fitted_values()
        assert len(fv) > 0
