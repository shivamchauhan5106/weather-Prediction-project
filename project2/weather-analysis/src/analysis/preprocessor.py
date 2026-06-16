"""
src/analysis/preprocessor.py
──────────────────────────────
Clean, validate, and enrich raw weather DataFrames before modelling.

Pipeline steps
--------------
1. Drop fully-empty columns
2. Enforce datetime index
3. Fill / interpolate missing values
4. Add derived features (month, season, lag, rolling stats)
5. Normalise numeric columns (optional)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

log = logging.getLogger(__name__)


class WeatherPreprocessor:
    """Transform a raw weather DataFrame into analysis-ready form."""

    def __init__(self, target_col: str = "temp_mean"):
        self.target_col = target_col
        self._scaler: MinMaxScaler | None = None

    # ── Main entry-point ──────────────────────────────────────────────────────

    def run(self, df: pd.DataFrame, normalise: bool = False) -> pd.DataFrame:
        """
        Execute the full preprocessing pipeline.

        Parameters
        ----------
        df        : Raw DataFrame from any API client
        normalise : Scale numeric columns to [0, 1] via MinMaxScaler

        Returns
        -------
        pd.DataFrame  clean and feature-enriched
        """
        df = df.copy()
        df = self._enforce_datetime_index(df)
        df = self._drop_empty_columns(df)
        df = self._fill_missing(df)
        df = self._add_time_features(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)

        if normalise:
            df = self._normalise(df)

        log.info(
            "Preprocessed: %d rows, %d cols  (missing: %d total)",
            len(df), len(df.columns), df.isnull().sum().sum(),
        )
        return df

    # ── Steps ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _enforce_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df = df.set_index(pd.to_datetime(df["date"])).drop(columns=["date"])
            else:
                df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        return df

    @staticmethod
    def _drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
        before = len(df.columns)
        df = df.dropna(axis=1, how="all")
        dropped = before - len(df.columns)
        if dropped:
            log.debug("Dropped %d fully-empty columns", dropped)
        return df

    @staticmethod
    def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
        """Interpolate small gaps; forward/back-fill edge values."""
        numeric = df.select_dtypes(include="number")
        df[numeric.columns] = (
            numeric
            .interpolate(method="time", limit=7)
            .ffill()
            .bfill()
        )
        return df

    @staticmethod
    def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
        idx = df.index
        df["day_of_year"] = idx.day_of_year
        df["month"] = idx.month
        df["year"] = idx.year
        df["week"] = idx.isocalendar().week.astype(int)

        # Cyclical encoding so Jan and Dec are "close"
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

        # Season label
        df["season"] = df["month"].map(_month_to_season)
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.target_col not in df.columns:
            return df
        for lag in (1, 7, 14, 30):
            df[f"temp_lag_{lag}d"] = df[self.target_col].shift(lag)
        return df

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.target_col not in df.columns:
            return df
        for window in (7, 30):
            roll = df[self.target_col].rolling(window, min_periods=1)
            df[f"temp_rolling_mean_{window}d"] = roll.mean()
            df[f"temp_rolling_std_{window}d"] = roll.std()
        return df

    def _normalise(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        self._scaler = MinMaxScaler()
        df[numeric_cols] = self._scaler.fit_transform(df[numeric_cols])
        log.debug("Normalised %d numeric columns", len(numeric_cols))
        return df

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Undo normalisation (only valid if normalise=True was used)."""
        if self._scaler is None:
            raise RuntimeError("No scaler fitted — run with normalise=True first.")
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        df[numeric_cols] = self._scaler.inverse_transform(df[numeric_cols])
        return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _month_to_season(month: int) -> str:
    return {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }.get(month, "Unknown")
