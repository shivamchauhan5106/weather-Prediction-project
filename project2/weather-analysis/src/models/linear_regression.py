"""
src/models/linear_regression.py
─────────────────────────────────
Temperature trend forecasting via Ordinary Least-Squares regression.

Features used
─────────────
  • Ordinal day index      (captures the long-run trend)
  • Cyclical day-of-year   (captures seasonal pattern)
  • Lag features           (captures auto-correlation)
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

from config.settings import LR_CONFIG

log = logging.getLogger(__name__)


class TemperatureLinearModel:
    """
    Fit a (polynomial) linear regression on historical temperature data
    and forecast future values.
    """

    def __init__(
        self,
        target_col: str = "temp_mean",
        poly_degree: int = 2,
        test_size: float = LR_CONFIG.test_size,
    ):
        self.target_col = target_col
        self.poly_degree = poly_degree
        self.test_size = test_size

        self._model = LinearRegression()
        self._poly = PolynomialFeatures(degree=poly_degree, include_bias=False)
        self._feature_cols: list[str] = []
        self.metrics_: dict = {}

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "TemperatureLinearModel":
        """
        Train the model on a pre-processed DataFrame.

        Parameters
        ----------
        df : Must contain `target_col` and the time-feature columns produced
             by WeatherPreprocessor.

        Returns
        -------
        self
        """
        df = df.dropna(subset=[self.target_col])

        X, y = self._build_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, shuffle=False
        )

        X_train_p = self._poly.fit_transform(X_train)
        X_test_p = self._poly.transform(X_test)

        self._model.fit(X_train_p, y_train)

        # ── Evaluate ─────────────────────────────────────────────────
        y_pred = self._model.predict(X_test_p)
        self.metrics_ = {
            "mae": round(mean_absolute_error(y_test, y_pred), 3),
            "rmse": round(mean_squared_error(y_test, y_pred) ** 0.5, 3),
            "r2": round(r2_score(y_test, y_pred), 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
        log.info("LinearRegression fitted — MAE=%.2f°C  RMSE=%.2f°C  R²=%.4f",
                 self.metrics_["mae"], self.metrics_["rmse"], self.metrics_["r2"])
        return self

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Return predictions for a feature DataFrame."""
        X, _ = self._build_features(df)
        return pd.Series(
            self._model.predict(self._poly.transform(X)),
            index=df.index,
            name=f"{self.target_col}_lr_pred",
        )

    def forecast(self, start_date: date, n_days: int = 30) -> pd.DataFrame:
        """
        Generate a future forecast by extrapolating the trend.

        Parameters
        ----------
        start_date : First day to forecast
        n_days     : Number of days to forecast

        Returns
        -------
        pd.DataFrame  columns=[date, temp_predicted, lower_ci, upper_ci]
        """
        future_idx = pd.date_range(start_date, periods=n_days, freq="D")

        # Synthesise feature rows for future dates
        rows = []
        for d in future_idx:
            doy = d.timetuple().tm_yday
            rows.append({
                "day_index": (d - pd.Timestamp("2000-01-01")).days,
                "doy_sin": np.sin(2 * np.pi * doy / 365.25),
                "doy_cos": np.cos(2 * np.pi * doy / 365.25),
                "month_sin": np.sin(2 * np.pi * d.month / 12),
                "month_cos": np.cos(2 * np.pi * d.month / 12),
            })

        X_future = pd.DataFrame(rows, index=future_idx)
        X_poly = self._poly.transform(X_future[self._feature_cols])
        preds = self._model.predict(X_poly)

        # Naive confidence interval using training RMSE
        rmse = self.metrics_.get("rmse", 2.0)
        result = pd.DataFrame({
            "temp_predicted": preds,
            "lower_ci": preds - 1.96 * rmse,
            "upper_ci": preds + 1.96 * rmse,
        }, index=future_idx)
        result.index.name = "date"

        return result.round(2)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _build_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
        needed = ["doy_sin", "doy_cos", "month_sin", "month_cos"]
        present = [c for c in needed if c in df.columns]

        df2 = df.copy()
        df2["day_index"] = (df2.index - pd.Timestamp("2000-01-01")).days

        self._feature_cols = ["day_index"] + present
        X = df2[self._feature_cols]
        y = df2[self.target_col] if self.target_col in df2.columns else None
        return X, y
