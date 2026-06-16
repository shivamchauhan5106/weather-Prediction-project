"""
src/visualization/plots.py
────────────────────────────
All Matplotlib / Seaborn plots for the weather project.
Every function saves to FIGURES_DIR and returns the Figure object.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

from config.settings import FIGURES_DIR

log = logging.getLogger(__name__)

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PALETTE = sns.color_palette("muted")

SEASON_COLORS = {
    "Spring": "#4CAF50",
    "Summer": "#FF7043",
    "Autumn": "#FFA726",
    "Winter": "#42A5F5",
}


def _save(fig: plt.Figure, name: str) -> Path:
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    log.info("Saved figure → %s", path)
    return path


# ── 1. Temperature time-series ────────────────────────────────────────────────

def plot_temperature_series(
    df: pd.DataFrame,
    city: str = "Location",
    target_col: str = "temp_mean",
) -> plt.Figure:
    """Daily min / mean / max temperature with a long-term SMA overlay."""
    fig, ax = plt.subplots(figsize=(14, 5))

    if "temp_min" in df and "temp_max" in df:
        ax.fill_between(df.index, df["temp_min"], df["temp_max"],
                        alpha=0.15, color=PALETTE[0], label="Min–Max range")
    ax.plot(df.index, df[target_col], lw=0.8, color=PALETTE[0], label="Daily mean")

    sma30 = df[target_col].rolling(30, min_periods=1).mean()
    ax.plot(df.index, sma30, lw=2, color=PALETTE[1], label="30-day SMA")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Temperature History — {city}")
    ax.legend(loc="upper left")
    fig.tight_layout()

    _save(fig, "temperature_series")
    return fig


# ── 2. Forecast comparison ────────────────────────────────────────────────────

def plot_forecast(
    historical: pd.Series,
    forecast_df: pd.DataFrame,
    title: str = "Temperature Forecast",
    tail_days: int = 90,
) -> plt.Figure:
    """
    Plot the last `tail_days` of history plus the forecast with CI band.

    forecast_df must have columns: temp_predicted, lower_ci, upper_ci
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    hist_tail = historical.tail(tail_days)
    ax.plot(hist_tail.index, hist_tail.values, lw=1.2,
            color=PALETTE[0], label="Historical (last 90 days)")
    ax.plot(forecast_df.index, forecast_df["temp_predicted"],
            lw=2, color=PALETTE[3], label="Forecast", linestyle="--")
    ax.fill_between(
        forecast_df.index,
        forecast_df["lower_ci"],
        forecast_df["upper_ci"],
        alpha=0.2, color=PALETTE[3], label="95% CI",
    )

    ax.axvline(forecast_df.index[0], color="grey", linestyle=":", lw=1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    plt.xticks(rotation=30)
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    _save(fig, "forecast")
    return fig


# ── 3. Monthly box-plot ───────────────────────────────────────────────────────

def plot_monthly_boxplot(
    df: pd.DataFrame,
    target_col: str = "temp_mean",
    city: str = "Location",
) -> plt.Figure:
    """Box-whisker chart of temperature distribution by calendar month."""
    df2 = df[[target_col]].copy()
    df2["month"] = df2.index.month
    df2["month_name"] = df2.index.strftime("%b")

    ordered = list(pd.date_range("2000-01-01", periods=12, freq="MS").strftime("%b"))

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(
        data=df2, x="month_name", y=target_col,
        order=ordered, palette="coolwarm", ax=ax,
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Monthly Temperature Distribution — {city}")
    fig.tight_layout()

    _save(fig, "monthly_boxplot")
    return fig


# ── 4. Seasonal profiles ──────────────────────────────────────────────────────

def plot_seasonal_profile(seasonal_df: pd.DataFrame, city: str = "Location") -> plt.Figure:
    """Bar chart of mean ± std by season."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [SEASON_COLORS.get(s, "#9E9E9E") for s in seasonal_df.index]
    bars = ax.bar(seasonal_df.index, seasonal_df["mean"],
                  yerr=seasonal_df["std"], color=colors,
                  capsize=5, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f°C", padding=3, fontsize=10)
    ax.set_ylabel("Mean Temperature (°C)")
    ax.set_title(f"Seasonal Temperature Profile — {city}")
    fig.tight_layout()

    _save(fig, "seasonal_profile")
    return fig


# ── 5. Heatmap calendar ───────────────────────────────────────────────────────

def plot_temperature_heatmap(
    df: pd.DataFrame,
    target_col: str = "temp_mean",
    city: str = "Location",
) -> plt.Figure:
    """Pivot daily temperatures into a Year × Month heatmap."""
    df2 = df[[target_col]].copy()
    df2["year"] = df2.index.year
    df2["month"] = df2.index.strftime("%b")

    pivot = df2.pivot_table(values=target_col, index="year", columns="month", aggfunc="mean")
    month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    pivot = pivot[[m for m in month_order if m in pivot.columns]]

    fig, ax = plt.subplots(figsize=(13, max(4, len(pivot) * 0.5)))
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap="RdYlBu_r",
        linewidths=0.4, ax=ax, cbar_kws={"label": "°C"},
    )
    ax.set_title(f"Monthly Mean Temperature by Year — {city}")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()

    _save(fig, "temperature_heatmap")
    return fig


# ── 6. Anomaly plot ───────────────────────────────────────────────────────────

def plot_anomalies(
    series: pd.Series,
    anomalies: pd.DataFrame,
    title: str = "Temperature Anomalies",
) -> plt.Figure:
    """Highlight anomalous days on top of the full series."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(series.index, series.values, lw=0.7, color="#90A4AE", label="Daily mean")
    if not anomalies.empty:
        col = anomalies.columns[0]
        ax.scatter(anomalies.index, anomalies[col],
                   color="#E53935", zorder=5, s=25, label=f"Anomalies ({len(anomalies)})")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    _save(fig, "anomalies")
    return fig


# ── 7. Correlation heatmap ────────────────────────────────────────────────────

def plot_correlation(corr_matrix: pd.DataFrame) -> plt.Figure:
    """Triangular correlation heatmap for weather variables."""
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, vmin=-1, vmax=1,
        linewidths=0.4, ax=ax,
    )
    ax.set_title("Weather Variable Correlations")
    fig.tight_layout()

    _save(fig, "correlations")
    return fig


# ── 8. Annual trend ───────────────────────────────────────────────────────────

def plot_annual_trend(annual_df: pd.DataFrame, city: str = "Location") -> plt.Figure:
    """Annual mean temperature with a linear trend line."""
    years = annual_df.index.values.astype(float)
    temps = annual_df["mean_temp"].values

    # Fit trend line
    z = np.polyfit(years, temps, 1)
    trend_line = np.poly1d(z)(years)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(annual_df.index, temps, color=PALETTE[0], alpha=0.7, label="Annual mean")
    ax.plot(annual_df.index, trend_line, color="#E53935", lw=2,
            label=f"Trend: {z[0]:+.3f}°C/year")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Annual Temperature Trend — {city}")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend()
    fig.tight_layout()

    _save(fig, "annual_trend")
    return fig
