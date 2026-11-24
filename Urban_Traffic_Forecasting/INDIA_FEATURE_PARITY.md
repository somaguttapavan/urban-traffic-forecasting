# India feature parity — real next-day forecast

This document records how every Los Angeles dashboard feature now has an India
equivalent, using only the verified Kaggle daily Bangalore CSV. It also records
the one honest difference: **the India forecast horizon is the next recorded
day, not +30/+60 minutes**, because the source has no time-of-day field.

## Why the horizon differs

`data/raw/india/Banglore_traffic_Dataset.csv` contains 8,936 real rows with one
record per road per day, from 2022-01-01 to 2024-08-09. There is no hour,
minute, timestamp or sequence column. A +30/+60-minute India forecast would
require inventing sub-hourly data, so it is not done. The real +30/+60-minute
forecast remains the METR-LA LSTM for Los Angeles.

India rows are isolated from the METR-LA model, the METR-LA PostgreSQL
observation/prediction tables and every METR-LA metric.

## LA → India feature map

| Los Angeles feature | India equivalent | Page |
|---|---|---|
| LA overview | India overview (first / landing page) | `/` |
| Speed forecast (+30/+60, LSTM) | Next recorded day mean speed per area (separate MLP) | `/india_forecast` |
| Historical observations | Real daily rows, area-day aggregates, PostgreSQL copies | `/india_observations` |
| Sensor network map | 8 real areas at real OpenStreetMap coordinates, coloured by real CSV congestion | `/` and `/network` |
| Congestion analysis | Real 0-100 Congestion Level bands, trends, area/road rankings | `/india_congestion` |
| Model performance | Measured MAE/RMSE/MAPE/R², baselines, per-area error, training curves | `/india_model_performance` |
| Data quality | Row/duplicate/gap facts, chronological split, autocorrelation finding | `/india_data_quality` |
| Database & system | Two dedicated India tables, import report, saved forecasts | `/india_database` |
| LA forecast link | Direct link from India overview | `/forecast` |

India is the first navigation group and the landing page. The Los Angeles group
is still visible and explicitly labelled.

## The India next-day model

- Script: `python -m training.train_india_forecaster`
- Data: real area-day means from the verified CSV (6,051 rows from 8,936 road-day records)
- Samples: 5,939 causal sequences (each area's last 14 reported days → next reported day)
- Features: `lag1`, `lag3`, `lag7`, `roll7`, `roll14`, `std7`, target-day `dow`
- Architecture: `MLP 7 → 24 → 24 → 1` (817 parameters), target standardised on training statistics
- Split: chronological by target date, 70% train / 10% validation / 20% test
- Baselines: persistence, seasonal lag-7, and training-period historical mean
- Checkpoint: `models/trained/india_forecaster.pth`
- Config: `models/trained/india_model_config.json`
- Metrics: `results/india_evaluation/metrics.json`
- Comparison: `results/india_evaluation/model_comparison.csv`
- Test predictions: `results/india_evaluation/test_predictions.csv`

### Measured held-out result

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| IndiaNextDayMLP | 7.2999 | 9.2659 | 0.0312 |
| historical_mean | 7.3862 | 9.4163 | -0.0005 |
| seasonal_lag7 | 10.1869 | 12.9074 | -0.8798 |
| persistence | 10.4038 | 13.1214 | -0.9427 |

The trained model beats the best simple baseline slightly on this test set. The
small R² is a real property of the data: the global daily series has lag-1
correlation **-0.019** and lag-7 correlation **0.045**, so next-day speed is
mostly unpredictable from its own recent history. This is disclosed in the
model-performance and data-quality pages rather than hidden.

Congestion labels on the forecast page come from a documented linear fit of
Congestion Level against mean speed on **training dates only** (real CSV
correlation about -0.37). The "recent real congestion" column is the measured
mean of the last 14 days, shown for comparison; it is not a congestion forecast.

## Database separation

Two new tables were created in the same `urban_traffic_db` PostgreSQL database:

- `india_daily_observations` — one row per real (area, date), 6,051 rows, imported by
  `python -m database.import_india_data`.
- `india_next_day_predictions` — saved next-day forecasts, one row per
  (area, target_date, model_name).

The METR-LA tables (`traffic_observations`, `traffic_predictions`, sensors and
model runs) are untouched. Counts after import: 207 sensors / 1,182,384 METR-LA
observations / 6,051 India observations.

## Files added or extended

- `models/india_model.py`, `models/trained/india_forecaster.pth`, `models/trained/india_model_config.json`
- `backend/india_forecast_service.py`, extended `backend/india_service.py`
- `training/train_india_forecaster.py`
- `results/india_evaluation/*`, `results/database/india_import_report.json`
- `database/import_india_data.py`, extended `database/models.py`, `database/services.py`, `database/init_db.py`
- `frontend/data_access.py`, `frontend/components.py`
- `app_pages/10_india_forecast.py` … `app_pages/15_india_database.py`
- `tests/test_india_forecast.py`
- `streamlit_app.py` (India group expanded, still first)

## Verification

- `python -m pytest tests -q` → **97 passed**
- Streamlit AppTest smoke of all 15 pages → **0 exceptions per page**
- Live browser check: India overview is the landing page with links to all six
  new pages; the next-day forecast, model performance and database pages render
  real values; the LA forecast remains at `/forecast`.

No observation, coordinate, metric or database row was fabricated for this work.
