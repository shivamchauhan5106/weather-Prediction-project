"""
src/models/sarima.py
──────────────────────
SARIMA (Seasonal ARIMA) model for temperature forecasting.

Uses statsmodels SARIMAX under the hood.

Quick reference
───────────────
  ARIMA(p, d, q) × (P, D, Q, s)
    p  — AR order
    d  — differencing
    q  — MA order
    P  — seasonal AR
    D  — seasonal differencing
    Q  — seasonal MA
    s  — seasonal period (12 for monthly data, 365 for daily)
"""

from __future__ import annotations

import logging
import warnings

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from config.settings import SARIMA_CONFIG

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)   # suppress convergence warnings to stdout


class SARIMAModel:
    """Fit SARIMA on monthly-aggregated temperature and forecast ahead."""

    def __init__(
        self,
        target_col: str = "temp_mean",
        order: tuple = SARIMA_CONFIG.order,
        seasonal_order: tuple = SARIMA_CONFIG.seasonal_order,
        resample_freq: str = "ME",   # 'ME' = month-end
    ):
        self.target_col = target_col
        self.order = order
        self.seasonal_order = seasonal_order
        self.resample_freq = resample_freq

        self._result = None
        self._series: pd.Series | None = None
        self.aic_: float | None = None
        self.bic_: float | None = None

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "SARIMAModel":
        """
        Aggregate daily data to monthly means and fit SARIMA.

        Parameters
        ----------
        df : Pre-processed DataFrame with DatetimeIndex
        """
        series = (
            df[self.target_col]
            .dropna()
            .resample(self.resample_freq)
            .mean()
            .dropna()
        )
        self._series = series

        # Stationarity check (informational only)
        self._check_stationarity(series)

        log.info(
            "Fitting SARIMA%s × %s on %d monthly observations…",
            self.order, self.seasonal_order, len(series),
        )

        model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._result = model.fit(disp=False)
        self.aic_ = round(self._result.aic, 2)
        self.bic_ = round(self._result.bic, 2)
        log.info("SARIMA fitted — AIC=%.2f  BIC=%.2f", self.aic_, self.bic_)
        return self

    # ── Forecast ─────────────────────────────────────────────────────────────

    def forecast(self, n_months: int = 12) -> pd.DataFrame:
        """
        Produce a point + confidence-interval forecast for the next `n_months`.

        Returns
        -------
        pd.DataFrame  index=DatetimeIndex (monthly)
                      columns=[temp_predicted, lower_ci, upper_ci]
        """
        if self._result is None:
            raise RuntimeError("Call fit() first.")

        pred = self._result.get_forecast(steps=n_months)
        mean = pred.predicted_mean
        ci = pred.conf_int(alpha=0.05)

        result = pd.DataFrame({
            "temp_predicted": mean.values,
            "lower_ci": ci.iloc[:, 0].values,
            "upper_ci": ci.iloc[:, 1].values,
        }, index=mean.index).round(2)
        result.index.name = "date"
        return result

    # ── In-sample fitted values ───────────────────────────────────────────────

    def fitted_values(self) -> pd.Series:
        """Return in-sample fitted values for diagnostic plots."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        return self._result.fittedvalues.rename("sarima_fitted")

    def residuals(self) -> pd.Series:
        """Return model residuals."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        return self._result.resid.rename("sarima_residuals")

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def plot_diagnostics(self) -> None:
        """Display statsmodels diagnostic plots (requires matplotlib)."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        self._result.plot_diagnostics(figsize=(14, 8))

    def summary(self) -> str:
        """Return the statsmodels model summary as a string."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        return str(self._result.summary())

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _check_stationarity(series: pd.Series) -> None:
        adf = adfuller(series.dropna())
        p_val = adf[1]
        verdict = "STATIONARY" if p_val < 0.05 else "NON-STATIONARY"
        log.info("ADF test p=%.4f → %s (d may need increasing)", p_val, verdict)
