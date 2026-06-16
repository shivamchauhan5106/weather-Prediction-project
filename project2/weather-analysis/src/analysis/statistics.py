"""
src/analysis/statistics.py
────────────────────────────
Descriptive statistics, correlation analysis, and anomaly detection
for weather DataFrames.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)


class WeatherStatistics:
    """Compute descriptive and inferential stats on weather data."""

    def __init__(self, df: pd.DataFrame, target_col: str = "temp_mean"):
        self.df = df.copy()
        self.target = target_col

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> pd.DataFrame:
        """Extended describe() with skewness and kurtosis."""
        numeric = self.df.select_dtypes(include="number")
        base = numeric.describe().T
        base["skewness"] = numeric.skew()
        base["kurtosis"] = numeric.kurtosis()
        return base.round(3)

    # ── Monthly Profiles ──────────────────────────────────────────────────────

    def monthly_profile(self, col: str | None = None) -> pd.DataFrame:
        """Mean ± std per calendar month."""
        col = col or self.target
        g = self.df.groupby("month")[col] if "month" in self.df.columns else self.df[col].groupby(self.df.index.month)
        return pd.DataFrame({
            "mean": g.mean(),
            "std": g.std(),
            "min": g.min(),
            "max": g.max(),
        }).round(2)

    def seasonal_profile(self, col: str | None = None) -> pd.DataFrame:
        """Mean ± std per season (requires season column from preprocessor)."""
        col = col or self.target
        if "season" not in self.df.columns:
            raise ValueError("Run WeatherPreprocessor first to add season column.")
        g = self.df.groupby("season")[col]
        return pd.DataFrame({
            "mean": g.mean(),
            "std": g.std(),
            "count": g.count(),
        }).round(2)

    # ── Trends ────────────────────────────────────────────────────────────────

    def annual_trend(self, col: str | None = None) -> pd.DataFrame:
        """Compute annual mean and test for monotonic trend (Mann-Kendall)."""
        col = col or self.target
        annual = self.df[col].resample("YE").mean().dropna()

        mk = stats.kendalltau(np.arange(len(annual)), annual.values)

        log.info(
            "Annual trend (%s): τ=%.3f, p=%.4f", col, mk.statistic, mk.pvalue
        )
        return pd.DataFrame({
            "year": annual.index.year,
            "mean_temp": annual.values.round(2),
        }).assign(
            mann_kendall_tau=round(mk.statistic, 4),
            mann_kendall_p=round(mk.pvalue, 4),
        ).set_index("year")

    # ── Anomalies ─────────────────────────────────────────────────────────────

    def detect_anomalies(
        self,
        col: str | None = None,
        z_threshold: float = 2.5,
    ) -> pd.DataFrame:
        """
        Flag observations whose z-score exceeds `z_threshold`.

        Returns only the anomalous rows, with an added `z_score` column.
        """
        col = col or self.target
        series = self.df[col].dropna()
        z = np.abs(stats.zscore(series))
        mask = z > z_threshold
        result = self.df.loc[series.index[mask], [col]].copy()
        result["z_score"] = z[mask].round(3)
        log.info("Found %d anomalies in %s (z > %.1f)", len(result), col, z_threshold)
        return result.sort_values("z_score", ascending=False)

    # ── Correlation ───────────────────────────────────────────────────────────

    def correlation_matrix(self, method: str = "pearson") -> pd.DataFrame:
        """Return correlation matrix for all numeric columns."""
        return self.df.select_dtypes(include="number").corr(method=method).round(3)

    # ── Extreme Events ────────────────────────────────────────────────────────

    def extreme_events(
        self,
        temp_hot: float = 35.0,
        temp_cold: float = 0.0,
        precip_col: str = "precipitation",
        precip_heavy: float = 20.0,
    ) -> dict[str, pd.DataFrame]:
        """
        Identify heat waves, cold spells, and heavy-rain events.

        Returns
        -------
        dict with keys 'hot_days', 'cold_days', 'heavy_rain'
        """
        results: dict[str, pd.DataFrame] = {}

        col = self.target
        if col in self.df.columns:
            results["hot_days"] = self.df[self.df[col] >= temp_hot][[col]]
            results["cold_days"] = self.df[self.df[col] <= temp_cold][[col]]

        if precip_col in self.df.columns:
            results["heavy_rain"] = self.df[self.df[precip_col] >= precip_heavy][[precip_col]]

        for key, subset in results.items():
            log.info("Extreme — %s: %d days", key, len(subset))

        return results
