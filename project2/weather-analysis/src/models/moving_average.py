"""
src/models/moving_average.py
──────────────────────────────
Simple & exponential moving-average models for temperature smoothing
and short-horizon forecasting.

Methods
───────
  SMA   — Simple Moving Average
  EMA   — Exponential Moving Average (pandas ewm)
  WMA   — Weighted Moving Average
  DEMA  — Double-EMA (trend-aware)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config.settings import MA_CONFIG

log = logging.getLogger(__name__)


class MovingAverageModel:
    """Moving-average smoothers and naive forecasters."""

    def __init__(
        self,
        target_col: str = "temp_mean",
        short_window: int = MA_CONFIG.short_window,
        long_window: int = MA_CONFIG.long_window,
    ):
        self.target_col = target_col
        self.short_window = short_window
        self.long_window = long_window
        self._last_series: pd.Series | None = None

    # ── Fit / Store reference series ──────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "MovingAverageModel":
        self._last_series = df[self.target_col].dropna()
        log.info("MovingAverageModel fitted on %d observations", len(self._last_series))
        return self

    # ── Smoothing ─────────────────────────────────────────────────────────────

    def sma(self, series: pd.Series | None = None, window: int | None = None) -> pd.Series:
        """Simple Moving Average."""
        s = self._resolve(series)
        w = window or self.short_window
        return s.rolling(w, min_periods=1).mean().rename(f"sma_{w}d")

    def ema(self, series: pd.Series | None = None, span: int | None = None) -> pd.Series:
        """Exponential Moving Average."""
        s = self._resolve(series)
        sp = span or self.short_window
        return s.ewm(span=sp, adjust=False).mean().rename(f"ema_{sp}d")

    def wma(self, series: pd.Series | None = None, window: int | None = None) -> pd.Series:
        """Weighted Moving Average (linear weights, recent = heavier)."""
        s = self._resolve(series)
        w = window or self.short_window
        weights = np.arange(1, w + 1)
        return (
            s.rolling(w, min_periods=1)
            .apply(lambda x: np.dot(x[-len(x):], weights[-len(x):]) / weights[-len(x):].sum(), raw=True)
            .rename(f"wma_{w}d")
        )

    def dema(self, series: pd.Series | None = None, span: int | None = None) -> pd.Series:
        """Double Exponential Moving Average — reduces EMA lag."""
        s = self._resolve(series)
        sp = span or self.short_window
        e1 = s.ewm(span=sp, adjust=False).mean()
        e2 = e1.ewm(span=sp, adjust=False).mean()
        return (2 * e1 - e2).rename(f"dema_{sp}d")

    # ── All smoothers at once ─────────────────────────────────────────────────

    def all_smoothers(self, series: pd.Series | None = None) -> pd.DataFrame:
        """Return a DataFrame with all four smoothers + the raw series."""
        s = self._resolve(series)
        return pd.DataFrame({
            "raw": s,
            f"sma_{self.short_window}d": self.sma(s, self.short_window),
            f"sma_{self.long_window}d": self.sma(s, self.long_window),
            f"ema_{self.short_window}d": self.ema(s, self.short_window),
            f"dema_{self.short_window}d": self.dema(s, self.short_window),
        })

    # ── Naive forecast (last EMA value, flat projection) ─────────────────────

    def forecast(self, n_days: int = 14) -> pd.DataFrame:
        """
        Naive flat forecast: project the last EMA value `n_days` into
        the future with a uncertainty band that widens over time.

        Returns
        -------
        pd.DataFrame   columns=[temp_predicted, lower_ci, upper_ci]
        """
        if self._last_series is None:
            raise RuntimeError("Call fit() before forecast().")

        s = self._last_series
        last_ema = self.ema(s).iloc[-1]
        daily_std = s.tail(30).std()

        future_idx = pd.date_range(
            s.index[-1] + pd.Timedelta("1D"),
            periods=n_days,
            freq="D",
        )
        uncertainty = np.sqrt(np.arange(1, n_days + 1)) * daily_std * 0.5

        return pd.DataFrame({
            "temp_predicted": last_ema,
            "lower_ci": last_ema - 1.96 * uncertainty,
            "upper_ci": last_ema + 1.96 * uncertainty,
        }, index=future_idx).round(2)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _resolve(self, series: pd.Series | None) -> pd.Series:
        if series is not None:
            return series
        if self._last_series is not None:
            return self._last_series
        raise ValueError("Provide a series or call fit() first.")
