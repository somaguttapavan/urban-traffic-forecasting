# Evaluation of the two user-provided India Kaggle datasets

**Date:** 2026-11-17. Both URLs were supplied by the user as candidate India data.
**Method:** real metadata via Kaggle SDK (`get_dataset` / `list_dataset_files`) plus
direct download and inspection of the small dataset. No data was fabricated.

## Verdict: neither dataset can support the required +30 / +60-minute speed forecast

The whole system predicts **traffic speed 30 and 60 minutes into the future** from
fine-grained sensor time series (METR-LA = 207 fixed sensors every 5 minutes).
The required input is a genuine sub-hourly speed time series with repeated
observations at the same locations.

---

## Dataset 1 — `manjotpahwa/indian-driving-dataset` (Indian Driving Dataset)

| Property | Value |
|---|---|
| Title | Indian Driving Dataset |
| Size | **9,043,263,682 bytes (~9.04 GB)** |
| Content | Front-facing camera images, 10,000 images, 182 drive sequences, 34 annotated classes |
| Cities | Hyderabad, Bangalore and outskirts |
| License | Unknown |
| Usability rating | 0.4375 |
| Files | `idd20kII/gtFine/...` image + polygon-annotation JSON files |

**Why it fails:** it is a **computer-vision semantic-segmentation dataset** (road-scene
images and polygons). It has **no traffic speed time series, no fixed sensor IDs, and
no timestamped speed observations**. It cannot produce a +30/+60-minute speed forecast
without an entirely different computer-vision research project. Downloading 9 GB of
images would not change this. A partial 1.2 GB download was made only to confirm the
file types and was then deleted.

---

## Dataset 2 — `preethamgouda/banglore-city-traffic-dataset` (Bangalore's Traffic Pulse)

| Property | Value |
|---|---|
| File | `Banglore_traffic_Dataset.csv` (1,535,462 bytes) |
| License | CC0: Public Domain |
| Rows / Columns | 8,936 / 16 |
| Date range | 2022-01-01 → 2024-08-09 (952 consecutive **days**) |
| Locations | 8 areas, 16 road/intersection names |
| Granularity | **one row per road per DAY** — no time-of-day column |
| Key columns | `Average Speed`, `Congestion Level`, `Traffic Volume`, `Travel Time Index`, weather, etc. |

**Measured facts:**
- Consecutive dates differ by exactly 1 day (951 of 951 gaps).
- No hour/minute field exists (`Travel Time Index` is not a timestamp).
- 4–15 roads per day; `(Date, Road)` is unique — there is **no repeated sub-daily measurement**.
- Heavy clipping suggests generated/estimated values rather than raw sensor readings:
  `Travel Time Index = 1.5` in 58.5% of rows, `Congestion Level = 100` in 43.5%,
  `Road Capacity Utilization = 100` in 73.7%.

**Why it fails for +30/+60-minute forecasting:**
With only **one daily average per road**, there is no 30-minute or 60-minute signal to
learn or verify. Forecasting "+30 minutes" from daily data would be fabricated — exactly
what this project forbids. Any congestion label here is also a provided daily index,
not something derivable from a predicted short-horizon speed.

It *could* support a different, honest task: **next-day daily** speed/congestion
forecasting — but that is a different problem from the one specified, would require a
full rebuild, and the data appears estimated/synthetic rather than real sensor data.

---

## Decision (user-selected on 2026-11-17): **Option A — keep METR-LA**

The user chose **A. Keep METR-LA; log datasets as rejected**. Therefore:

- The project is **not rebuilt**. All data, model weights, metrics, PostgreSQL rows,
  dashboard values, reports and the export remain unchanged and are still valid
  **for METR-LA / Los Angeles only**.
- India remains the **preferred source in code** (`--source auto` tries India first),
  but the two datasets above are **explicitly rejected and blocked**:
  `data_collection/india_source.py::REJECTED_INDIA_SOURCES` lists both Kaggle handles
  with reasons, and `load_india_source()` refuses to activate either one. Attempting
  to configure them produces a clear "Rejected India dataset" error and falls back
  to METR-LA. Locked in by 4 regression tests.
- This is a factual provenance record, not fabricated data. No dataset content was
  copied into the project.

If a future **real, sub-hourly India speed dataset** (e.g. loop detectors or probe
speed observations at 5-minute/1-minute intervals with fixed locations) is supplied,
it can be configured via `INDIA_SOURCE_SETUP.md` and would trigger a full rebuild.
Daily aggregates or camera images cannot satisfy the +30/+60-minute task.

---

## Supplementary India data added on user request (2026-11-17)

The user then explicitly asked to **add India data too**. The real, CC0-licensed
Bangalore CSV was therefore added as **supplementary reference data**, without
changing the forecasting system:

| Item | Detail |
|---|---|
| File | `data/raw/india/Banglore_traffic_Dataset.csv` (1,535,462 bytes) |
| Hash | SHA-256 `2d7636e53b641a0427eb2d675f9b7747de7f68661c5c97d9dc8ee8e0b42e3d77` (verified) |
| Provenance | `data/raw/india/india_dataset_manifest.json` (Kaggle handle, URL, license, limitation) |
| Backend | `backend/india_service.py` — reads real rows only; no imputation or generation |
| Dashboard | **First page / landing view — "India overview"** (`app_pages/9_india_daily.py`), listed under "India (first preference)" in navigation |
| Map | `data/raw/india/india_area_coordinates.json` — real OSM locations (ODbL 1.0) for the 8 CSV areas, joined to real mean congestion in `backend/india_service.mapped_areas()`. Shown on the India page and the Network map page; the "Sensor network" panel defaults to India. |
| Tests | `tests/test_india_supplementary.py` (6 tests: hash, facts, isolation, navigation) |

**Hard isolation:** `india_service` is NOT imported by `prediction_service`,
`traffic_service`, `congestion_service`, `train_lstm.py` or `evaluate_model.py`.
The India rows are **not** in PostgreSQL observations, **not** in the model,
and **not** in any reported metric. The dashboard page is explicitly labelled
"daily resolution · NOT used for the +30/+60-minute speed forecast".
The original METR-LA build, metrics, database, export contents and all honest
caveats remain unchanged.
