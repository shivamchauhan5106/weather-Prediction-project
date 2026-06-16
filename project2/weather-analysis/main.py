"""
main.py
────────
Weather Analysis & Prediction — Full Pipeline

Usage
─────
  python main.py                          # default city from .env
  python main.py --city Paris --lat 48.85 --lon 2.35
  python main.py --city Tokyo --lat 35.68 --lon 139.69 --api nasa
  python main.py --no-plots              # skip matplotlib output
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

# ── Rich logging ──────────────────────────────────────────────────────────────
try:
    from rich.logging import RichHandler # type: ignore
    from rich.console import Console    # type: ignore
    from rich.logging import RichHandler # type: ignore
    from rich.panel import Panel# type: ignore
    from rich.table import Table# type: ignore

    console = Console()
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
    )
    RICH = True
except ImportError:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    RICH = False

log = logging.getLogger("weather")

# ── Project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from config import settings as cfg
from src.api.open_meteo import OpenMeteoClient
from src.api.nasa_power import NASAPowerClient
from src.analysis.preprocessor import WeatherPreprocessor
from src.analysis.statistics import WeatherStatistics
from src.models.linear_regression import TemperatureLinearModel
from src.models.moving_average import MovingAverageModel
from src.models.sarima import SARIMAModel
from src.visualization import plots


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Weather Analysis & Prediction")
    p.add_argument("--city",    default=cfg.DEFAULT_CITY)
    p.add_argument("--lat",     type=float, default=cfg.DEFAULT_LAT)
    p.add_argument("--lon",     type=float, default=cfg.DEFAULT_LON)
    p.add_argument("--api",     choices=["openmeteo", "nasa"], default="openmeteo",
                   help="Data source for historical weather")
    p.add_argument("--no-plots", action="store_true", help="Skip matplotlib output")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Steps
# ─────────────────────────────────────────────────────────────────────────────

def step_fetch(api: str, lat: float, lon: float) -> object:
    """Return a raw DataFrame from the chosen API."""
    if api == "openmeteo":
        client = OpenMeteoClient()
        raw = client.fetch_historical(lat, lon, cfg.HISTORY_START, cfg.HISTORY_END)
    else:  # nasa
        client = NASAPowerClient()
        raw = client.fetch_historical(lat, lon, cfg.HISTORY_START, cfg.HISTORY_END)

    log.info("Fetched %d rows of historical data from %s", len(raw), api.upper())
    raw.to_csv(cfg.DATA_RAW_DIR / "raw_weather.csv")
    return raw


def step_preprocess(raw):
    """Clean and feature-engineer the raw data."""
    proc = WeatherPreprocessor(target_col="temp_mean")
    df = proc.run(raw, normalise=False)
    df.to_csv(cfg.DATA_PROCESSED_DIR / "processed_weather.csv")
    log.info("Preprocessed shape: %s", df.shape)
    return df


def step_statistics(df, city: str) -> WeatherStatistics:
    """Print key statistics and save anomaly CSV."""
    stats = WeatherStatistics(df)

    if RICH:
        _print_rich_summary(stats.summary(), city)
    else:
        print(stats.summary().to_string())

    # Monthly profile
    monthly = stats.monthly_profile()
    monthly.to_csv(cfg.DATA_PROCESSED_DIR / "monthly_profile.csv")

    # Annual trend
    annual = stats.annual_trend()
    annual.to_csv(cfg.DATA_PROCESSED_DIR / "annual_trend.csv")
    log.info("Mann-Kendall τ=%.3f  p=%.4f",
             annual["mann_kendall_tau"].iloc[0],
             annual["mann_kendall_p"].iloc[0])

    # Anomalies
    anomalies = stats.detect_anomalies(z_threshold=2.5)
    anomalies.to_csv(cfg.DATA_PROCESSED_DIR / "anomalies.csv")

    return stats, annual, anomalies # type: ignore


def step_models(df) -> dict:
    """Train all three models and collect forecasts."""
    results = {}

    # ── Linear Regression ─────────────────────────────────────────────────
    log.info("Training Linear Regression…")
    lr = TemperatureLinearModel(poly_degree=2)
    lr.fit(df)
    lr_forecast = lr.forecast(date.today(), n_days=cfg.FORECAST_DAYS)
    results["lr"] = {"model": lr, "forecast": lr_forecast, "metrics": lr.metrics_}
    log.info("LR metrics: %s", lr.metrics_)

    # ── Moving Average ────────────────────────────────────────────────────
    log.info("Computing Moving Averages…")
    ma = MovingAverageModel()
    ma.fit(df)
    ma_forecast = ma.forecast(n_days=cfg.FORECAST_DAYS)
    results["ma"] = {"model": ma, "forecast": ma_forecast}

    # ── SARIMA ────────────────────────────────────────────────────────────
    log.info("Fitting SARIMA…")
    sarima = SARIMAModel()
    sarima.fit(df)
    sarima_forecast = sarima.forecast(n_months=3)
    results["sarima"] = {
        "model": sarima,
        "forecast": sarima_forecast,
        "aic": sarima.aic_,
        "bic": sarima.bic_,
    }
    log.info("SARIMA AIC=%.2f  BIC=%.2f", sarima.aic_, sarima.bic_)

    return results


def step_visualise(df, stats_obj, annual, anomalies, model_results, city: str):
    """Generate and save all charts."""
    log.info("Generating visualisations…")

    plots.plot_temperature_series(df, city=city)
    plots.plot_monthly_boxplot(df, city=city)
    plots.plot_temperature_heatmap(df, city=city)

    seasonal = stats_obj.seasonal_profile()
    plots.plot_seasonal_profile(seasonal, city=city)

    plots.plot_annual_trend(annual, city=city)
    plots.plot_anomalies(df["temp_mean"], anomalies, title=f"Temperature Anomalies — {city}")
    plots.plot_correlation(stats_obj.correlation_matrix())

    # LR forecast vs last 90 days
    lr_fc = model_results["lr"]["forecast"]
    plots.plot_forecast(df["temp_mean"], lr_fc, title=f"Linear Regression Forecast — {city}")

    # SARIMA forecast
    sarima_monthly = df["temp_mean"].resample("ME").mean().dropna()
    sarima_fc = model_results["sarima"]["forecast"]
    plots.plot_forecast(
        sarima_monthly, sarima_fc,
        title=f"SARIMA 3-Month Forecast — {city}", tail_days=24,
    )

    log.info("All figures saved to %s", cfg.FIGURES_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# Rich helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_rich_summary(summary_df, city: str):
    table = Table(title=f"[bold]Summary Statistics — {city}[/bold]", show_lines=True)
    table.add_column("Variable", style="cyan")
    for col in summary_df.columns:
        table.add_column(col, justify="right")
    for idx, row in summary_df.iterrows():
        table.add_row(str(idx), *[str(v) for v in row])
    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if RICH:
        console.print(Panel.fit(
            f"[bold cyan]Weather Analysis & Prediction[/bold cyan]\n"
            f"City: [yellow]{args.city}[/yellow]  "
            f"Lat: {args.lat}  Lon: {args.lon}  "
            f"API: {args.api.upper()}\n"
            f"History: {cfg.HISTORY_START} → {cfg.HISTORY_END}  |  "
            f"Forecast: {cfg.FORECAST_DAYS} days ahead",
            border_style="bright_blue",
        ))

    # ── Pipeline ──────────────────────────────────────────────────────────────
    raw = step_fetch(args.api, args.lat, args.lon)
    df = step_preprocess(raw)
    stats_obj, annual, anomalies = step_statistics(df, args.city)# type: ignore
    model_results = step_models(df)

    if not args.no_plots:
        step_visualise(df, stats_obj, annual, anomalies, model_results, args.city)

    # ── Save forecasts ────────────────────────────────────────────────────────
    for key in ("lr", "ma", "sarima"):
        fc = model_results[key]["forecast"]
        fc.to_csv(cfg.DATA_PROCESSED_DIR / f"forecast_{key}.csv")

    log.info("[green]✓ Pipeline complete![/green]" if RICH else "✓ Pipeline complete!")


if __name__ == "__main__":
    main()
