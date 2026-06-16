# 🌦️ Weather Analysis & Prediction

A production-ready Python project that fetches **real weather data** from multiple APIs, performs statistical analysis, and predicts future temperature trends using three different modelling approaches.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **3 real APIs** | Open-Meteo (free, no key), NASA POWER (free, no key), OpenWeatherMap (free tier) |
| **Preprocessing** | Missing-value interpolation, cyclical encoding, lag & rolling features |
| **Statistics** | Descriptive stats, Mann-Kendall trend test, z-score anomaly detection |
| **Models** | Linear Regression · Moving Average (SMA/EMA/DEMA) · SARIMA |
| **Visualisations** | 8 publication-quality Matplotlib/Seaborn charts auto-saved to `outputs/figures/` |
| **Tests** | Offline pytest suite with mocked HTTP (API + models) |
| **VS Code** | Pre-configured `settings.json`, `launch.json` (6 run configs), extension recommendations |

---

## 📁 Project Structure

```
weather-analysis/
├── main.py                    # ← Run the full pipeline from here
├── requirements.txt
├── .env.example               # Copy to .env and add your API keys
│
├── config/
│   └── settings.py            # All API URLs, date windows, model params
│
├── src/
│   ├── api/
│   │   ├── open_meteo.py      # Free — no key needed
│   │   ├── nasa_power.py      # Free — no key needed
│   │   └── openweathermap.py  # Free tier (OPENWEATHER_API_KEY in .env)
│   ├── analysis/
│   │   ├── preprocessor.py    # Clean, enrich, feature-engineer
│   │   └── statistics.py      # Descriptive stats, trends, anomalies
│   ├── models/
│   │   ├── linear_regression.py
│   │   ├── moving_average.py
│   │   └── sarima.py
│   └── visualization/
│       └── plots.py           # 8 chart functions
│
├── tests/
│   ├── test_api.py            # API clients (mocked HTTP)
│   └── test_models.py         # Models + preprocessor
│
├── data/
│   ├── raw/                   # Auto-filled by main.py
│   └── processed/             # Auto-filled by main.py
│
├── outputs/
│   └── figures/               # PNG charts saved here
│
└── .vscode/
    ├── settings.json
    ├── launch.json            # 6 debug configurations
    └── extensions.json
```

---

## 🚀 Quick Start

### 1. Clone / open in VS Code

```bash
cd weather-analysis
code .
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment (optional)

```bash
cp .env.example .env
# Edit .env — at minimum, set DEFAULT_CITY / DEFAULT_LAT / DEFAULT_LON
# Add OPENWEATHER_API_KEY if you want current conditions + 5-day forecast
```

> **Open-Meteo** and **NASA POWER** work with **zero configuration** — no API key needed.

### 5. Run the pipeline

```bash
# Default city (London unless you changed .env)
python main.py

# Specific city
python main.py --city Mumbai --lat 19.07 --lon 72.87

# Use NASA POWER as data source
python main.py --api nasa --city Paris --lat 48.85 --lon 2.35

# Skip charts (faster)
python main.py --no-plots
```

### 6. Or press **F5** in VS Code

Six pre-built launch configurations appear in the Run & Debug panel.

---

## 📊 Generated Outputs

After running, check:

| Path | Content |
|---|---|
| `outputs/figures/temperature_series.png` | Daily min/mean/max + 30-day SMA |
| `outputs/figures/monthly_boxplot.png` | Temperature distribution by month |
| `outputs/figures/temperature_heatmap.png` | Year × Month mean temperature |
| `outputs/figures/seasonal_profile.png` | Mean ± std per season |
| `outputs/figures/annual_trend.png` | Annual means with trend line |
| `outputs/figures/anomalies.png` | Flagged outlier days |
| `outputs/figures/correlations.png` | Variable correlation heatmap |
| `outputs/figures/forecast.png` | LR / SARIMA forecast with CI band |
| `data/processed/forecast_lr.csv` | Linear Regression forecast |
| `data/processed/forecast_sarima.csv` | SARIMA monthly forecast |
| `data/processed/anomalies.csv` | Anomalous days |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

All tests run **offline** (HTTP is mocked) — no API calls needed.

---

## 🔑 API Reference

### Open-Meteo (primary — no key)
- Historical archive: `https://archive-api.open-meteo.com/v1/archive`
- 16-day forecast: `https://api.open-meteo.com/v1/forecast`
- Docs: https://open-meteo.com/en/docs

### NASA POWER (no key)
- Daily climate data back to 1981
- Endpoint: `https://power.larc.nasa.gov/api/temporal/daily/point`
- Docs: https://power.larc.nasa.gov/docs/

### OpenWeatherMap (free tier)
- Sign up: https://openweathermap.org/api
- Free plan: current conditions + 5-day/3-hour forecast
- Set `OPENWEATHER_API_KEY` in `.env`

---

## 🏗️ Extending the Project

**Add a new city** — just pass `--city` / `--lat` / `--lon` at runtime.

**Add a new model** — create `src/models/my_model.py`, follow the `fit()` / `forecast()` interface, import in `main.py`.

**Add a new API** — create `src/api/my_api.py`, return a DataFrame with a `DatetimeIndex` and a `temp_mean` column, register it in `main.py`'s `step_fetch()`.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pandas` / `numpy` | Data wrangling |
| `requests` | HTTP calls to all APIs |
| `scikit-learn` | Linear Regression, preprocessing |
| `statsmodels` | SARIMA, ADF stationarity test |
| `matplotlib` / `seaborn` | Static charts |
| `scipy` | Mann-Kendall τ, z-scores |
| `rich` | Coloured terminal output |
| `python-dotenv` | `.env` loading |
