# India traffic source — setup (preferred source, not yet supplied)

**Status:** India is the **first-preference source in code**. Real, CC0-licensed
Bangalore daily data is included as **supplementary** (`data/raw/india/`, page 9),
but it **cannot be used for the +30/+60-minute forecast** and none of it is
fabricated or mixed into the model. The running forecasting system, all measured
metrics, the trained model and PostgreSQL contents are still built entirely on
the verified LA dataset (`witgaw/METR-LA`).

Nothing in this project changes until you provide a **real** India dataset.

---

## 1. Preference order

`python -m data_collection.download_dataset` (default `--source auto`) now tries:

1. **India** — the preferred source (configuration below). The real daily
   Bangalore data is also the **first page in the dashboard** (landing page).
2. **METR-LA primary** — `witgaw/METR-LA` (currently used for the +30/+60-min forecast)
3. **METR-LA alternative** — `THULab/METR-LA`

If the India source is not configured, it is **skipped with an explicit message**
and METR-LA is used exactly as before. A source switch is always recorded in
`data/raw/dataset_manifest.json` — never silent.

> **Already evaluated and rejected (do not configure these):** the two Kaggle
> datasets supplied so far — `manjotpahwa/indian-driving-dataset` (9 GB of camera
> images, no speed series) and `preethamgouda/banglore-city-traffic-dataset`
> (daily-only rows, no 30/60-minute signal) — **cannot support the required task**.
> They are blocked in code (`REJECTED_INDIA_SOURCES`) and any attempt to configure
> them fails with a clear error. Evidence and the user's decision are in
> `INDIA_DATASETS_EVALUATION.md`. A future source must be **real sub-hourly speed
> data at fixed locations** to be eligible.

You can also force one source: `--source india`, `--source primary`,
`--source alternative`.

---

## 2. What I need from you

Either:

- **the dataset files themselves** (a folder of CSV/Parquet/JSON with real
  traffic observations), or
- **Kaggle access** (account/credentials plus the dataset slug), or
- a public URL for a real India traffic dataset.

I will **verify** the source (provenance, license, file hashes, schema, real
timestamps and coordinates) before using it. I will not generate placeholder
data.

---

## 3. Activating the source

1. Put the real downloaded files in a local directory (e.g.
   `data/external/india_raw/`).
2. Copy the template and edit it:

   ```
   copy data_collection\india_source.example.json data_collection\india_source.json
   ```

3. Set `enabled: true`, fill in the real `source_url`, `license`, `dataset_name`,
   `notes`, `local_dir`, and the `files` list mapping each real source filename
   to a staging path **under `data/raw/india/`**.

   Example:

   ```json
   {
     "enabled": true,
     "label": "Delhi traffic (real, user-provided)",
     "dataset_name": "DelhiTraffic",
     "source_url": "https://www.kaggle.com/datasets/...",
     "license": "...",
     "notes": "Real Delhi traffic observations supplied by the user.",
     "local_dir": "data/external/india_raw",
     "files": [
       {"source_file": "train.csv", "local_path": "india/train.csv", "format": "csv"},
       {"source_file": "val.csv",   "local_path": "india/val.csv",   "format": "csv"},
       {"source_file": "test.csv",  "local_path": "india/test.csv",  "format": "csv"}
     ]
   }
   ```

4. Run `python -m data_collection.download_dataset --source india`.

The staging step copies only **real bytes**, computes SHA-256 for every file,
and refuses to overwrite the verified METR-LA files in `data/raw/`.

---

## 4. What happens after real India data exists

Because the whole pipeline was built on METR-LA's specific schema (207 sensors,
5-minute windows, pre-windowed parquet), switching data is a **full rebuild**,
not a config flip. With your real dataset I would:

1. Inspect its real schema, temporal resolution and coordinates.
2. Adapt `data_processing/` to that schema (no fabricated values).
3. Re-run preprocessing → training → evaluation with honest baselines.
4. Re-import into PostgreSQL and update the dashboard pages.
5. Regenerate every report and a new export.

Until then, all current results remain valid **for METR-LA / Los Angeles only**
and must never be presented as India traffic.

---

## 5. Relevant files

| File | Purpose |
|---|---|
| `data_collection/india_source.py` | Configurable real-India source slot and verifier |
| `data_collection/india_source.example.json` | Safe template (disabled by default) |
| `data_collection/india_source.json` | Your real config — not present until you supply it |
| `data_collection/download_dataset.py` | Source preference order and fallback logic |
| `tests/test_india_source_preference.py` | 12 tests: preference order, no fabrication, rejection of 2 unsuitable datasets, BOM config |
| `INDIA_DATASETS_EVALUATION.md` | Evidence and user decision for the two rejected Kaggle datasets |
