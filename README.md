# Urban Traffic Flow & Congestion Forecasting System

A complete local system built on **real data**: a trained LSTM that predicts
freeway speed at **+30 and +60 minutes** for 207 Los Angeles sensors, plus a
**separate India next-day forecast** for 8 Bangalore areas, PostgreSQL storage,
a reusable backend service layer, and a 15-page Streamlit dashboard.

> Historical Los Angeles data from 2012 — **not a live traffic feed**.
> No observations, coordinates or metrics in this project are fabricated.
>
> **India is the first preference**: first in downloader `--source auto`, first
> in navigation, and the landing page. The verified real Bangalore CSV is
> daily-only (no time-of-day), so the India model honestly predicts the **next
> recorded day**, never +30/+60 minutes. Every LA feature has an India
> equivalent (forecast, observations, congestion, model performance, data
> quality, database, map). Both models, metrics and database tables are fully
> separated. See `INDIA_FEATURE_PARITY.md` for the measured result and mapping.
> A real OSM map shows the 8 areas at their real coordinates (the CSV has none).

## Contents

| Path | Purpose |
|---|---|
| `data/raw/` | Verified METR-LA files + `india/` supplementary Bangalore CSV (hash-verified) and real OSM area coordinates |
| `data/processed/` | Reconstructed speed matrix, feature cube, splits, imputation report |
| `data/external/` | Dataset inspection facts |
| `models/trained/` | LA LSTM checkpoint/scaler/config + India MLP checkpoint/config |
| `results/evaluation/` | Measured LA test metrics, comparison CSV, evaluation charts |
| `results/india_evaluation/` | Measured India next-day metrics, comparison CSV, test predictions |
| `results/eda/`, `results/training/` | EDA charts, training history and candidate checkpoint |
| `database/` | Schema, connection, init, LA + India bulk import and query services |
| `backend/` | LA services + separate India daily/forecast services |
| `frontend/` | Cached Streamlit data access and shared UI components |
| `app_pages/`, `streamlit_app.py` | 15-page Streamlit dashboard, deep-navy traffic-intelligence theme |
| `tests/` | 97 automated tests covering every phase |
| `DATASET_REPORT.md`, `MODEL_TRAINING_REPORT.md`, `FINAL_TEST_REPORT.md` | Provenance, measured results and final verification |
| `INDIA_SOURCE_SETUP.md` | How to supply a real India dataset (preferred source) |
| `INDIA_DATASETS_EVALUATION.md` | Evidence + decision on the two rejected Kaggle datasets |
| `INDIA_FEATURE_PARITY.md` | India next-day model, feature map and measured result |

## PostgreSQL setup

Create a least-privilege role once (choose your own password), then let
`init_db` create the database and tables:

```sql
CREATE ROLE urban_traffic_app LOGIN PASSWORD 'choose_a_local_password' CREATEDB;
```

## Quick start

```bash
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # set DB_PASSWORD to the password chosen above
python -m database.init_db    # creates urban_traffic_db and tables
python -m pytest tests -q     # 97 passed
streamlit run app.py --server.port 8501
```

The trained model, scaler and processed arrays are already included, so the
dashboard runs without retraining. The raw parquet files and preprocessing code
are included for full reproducibility. To repopulate the database with real
observations, run `python -m database.import_traffic_data --stride 6` after
`init_db`. To load the real India daily rows into their own table, run
`python -m database.import_india_data`. To retrain the India next-day model,
run `python -m training.train_india_forecaster`.

See `FINAL_TEST_REPORT.md` for exact commands, measured outputs, honest
baseline results and known limitations.

## Security note

The real `.env` (containing the local database password) is **not** included in
the export. Only `.env.example` with placeholders is provided.
