# DATASET REPORT — METR-LA Traffic Forecasting Dataset

Generated during **Phase 1** of the Urban Traffic Flow & Congestion Forecasting System.
All figures below were measured from the actual downloaded files, not estimated.

> **Source preference update:** a real India traffic dataset is now configured as
> the **first-preference source in code** (`data_collection/india_source.py`,
> `--source auto` tries India first). No India data has been supplied, so nothing
> was downloaded or fabricated and the dataset **actually used remains METR-LA**.
> All figures below still describe METR-LA / Los Angeles only. See
> `INDIA_SOURCE_SETUP.md`.

---

## 1. Dataset source actually used

| Field | Value |
|---|---|
| Primary source (used) | `witgaw/METR-LA` — https://huggingface.co/datasets/witgaw/METR-LA |
| Repository commit / dataset version | `612eedcdb60280dadd414e70a7f3b37103667a55` |
| Last modified upstream | 2025-12-04T20:42:49Z |
| Download time (UTC) | 2026-11-17T06:45:05.807334+00:00 |
| Alternative source (available, not used) | `THULab/METR-LA` — https://huggingface.co/datasets/THULab/METR-LA |
| Original research | DCRNN — https://github.com/liyaguang/DCRNN |
| DOI | `10.57967/hf/6886` |
| License | MIT |
| Geographic scope | **Los Angeles County, California, USA** |

The primary source was reachable and passed every integrity check, so no fallback was needed. The downloader
(`data_collection/download_dataset.py`) is configured to try the documented alternative and to record an explicit
"ALTERNATIVE SOURCE USED" warning in `data/raw/dataset_manifest.json` if a switch ever occurs. Switching is never silent.

### PeMS investigation (optional second source)

The Caltrans PeMS portal (https://pems.dot.ca.gov/) and the official data-source page
(https://dot.ca.gov/programs/traffic-operations/mpr/pems-source) were checked. The portal states: *"To use this
site, you must apply for an account. Registration is free ... Accounts are typically approved within one to two
business days."* No PeMS credentials are available in this environment, therefore **no PeMS data was downloaded**.
The ingestion layer remains modular so a PeMS connector can be added later without changing the model interface.

---

## 2. Files downloaded and verified

Stored unchanged under `data/raw/`. Total: **229.3 MB** across 8 files.

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `train.parquet` | 157,141,808 | `bf9729fb89854e838e4891a7e7bec6665c1249324d9cbaf2d8eccb988de3299a` |
| `val.parquet` | 22,552,729 | `40ed97e9cf42f3863be80a82ae47291eb92eb67f279e42ed322d6c48d47071f6` |
| `test.parquet` | 43,026,501 | `d5ef7e33df010a83c96f4972d81cdfda79e36000eae99077709e9cad8ab68144` |
| `sensor_graph/adj_mx.npy` | 171,524 | `9b198090f595fb5b988e6cde9c267b305bad36cd3f34d17848be357ad8678765` |
| `sensor_graph/adj_mx_mapping.json` | 3,226 | `029b85c953a01c0a41101385fe0904c7dea0046307a217226d2c91b3044ebec4` |
| `sensor_graph/distances.csv` | 6,393,349 | `072e7aaadd58d691f34fe528a2b10c12f5f7d616916d5092eba01aeb50971156` |
| `sensor_graph/sensor_locations.csv` | 5,585 | `ab2e797c2dc099c0f2a407e2600b7d6b9620d63b77369465d7415841b30c9239` |
| `source_README.md` | 3,615 | `293b5bfc5ca8d3c3b0359c5f64347366768628a64dc31c39eff2a9f245d12574` |

Verification performed: remote file size matched local size, SHA-256 recorded, parquet metadata read successfully,
and a second run of the downloader skipped all 8 files ("already verified"), confirming repeatability.

---

## 3. Schema and dimensions

The Hugging Face release stores **pre-windowed** METR-LA records rather than the raw 34,249 × 207 matrix.
Each row describes one sensor at one reference time `t0`:

- `node_id` (0–206) — sensor index, maps to the physical `sensor_id` via `adj_mx_mapping.json`.
- `t0_timestamp` — ISO-8601 reference time.
- `x_t-11_d0` … `x_t+0_d0` — **12 historical speed values** (5-minute spacing → 60 minutes of history).
- `y_t+1_d0` … `y_t+12_d0` — **12 future speed values** (5 → 60 minutes ahead).
- `_d1` columns — time-of-day feature, normalised to 0–1 (`x_t+0_d1 = 0.038194` at 00:55 ≈ 55/1440).

50 columns per split. `d0` is traffic **speed in mph**, not volume, not occupancy.

| Split | Rows | Reference timestamps | Sensors | Speed cells |
|---|---:|---:|---:|---:|
| train | 4,962,618 | 23,974 | 207 | 119,102,832 |
| val | 708,975 | 3,425 | 207 | 17,015,400 |
| test | 1,417,950 | 6,850 | 207 | 34,030,800 |
| **Total** | **7,089,543** | **34,249** | 207 | 170,289,032 |

Note: the original DCRNN literature quotes ≈34,272 five-minute intervals; this particular conversion contains
34,249 complete windows. The difference comes from the first 11 historical steps needing to exist before a window
can be emitted. No synthetic observations were added.

---

## 4. Time coverage and sampling interval

- First reference timestamp: **2012-03-01T00:55:00**
- Last reference timestamp: **2012-06-27T22:55:00**
- Coverage: **118.92 days** (≈4 months) of Los Angeles freeway traffic.
- Sampling interval: exactly **300 seconds (5 minutes)** — 100 % of consecutive timestamp differences.
- Split boundaries are contiguous: train ends `2012-05-23T06:40:00`, val starts `06:45:00`;
  val ends `2012-06-04T04:05:00`, test starts `04:10:00`. No leakage via overlap.
- Split ratio by timestamps: 70.0 % / 10.0 % / 20.0 % (23,974 / 3,425 / 6,850).

---

## 5. Data-quality findings (measured)

| Check | Result |
|---|---|
| Duplicate `(node_id, t0_timestamp)` rows | **0** in every split |
| NaN / infinite speed cells | **0** (the HF conversion already imputed missing source values) |
| Speed range | **0.0 – 70.0 mph** in every split |
| Mean speed | train **54.41 mph**, val **54.80 mph**, test **50.77 mph** |
| Speed cells equal to 0.0 mph | train **8,491,652 (7.13 %)**, val **1,184,965 (6.96 %)**, test **4,120,155 (12.11 %)** |
| Speed cells above 100 mph | **0** |

**Interpretation of the zero values:** METR-LA loop-detector speeds are strictly positive when a valid reading
exists. The zeros in this conversion are therefore imputation/outage markers inherited from the original dataset's
missing observations — not genuine free-flow measurements. Treating them as 0 mph would severely bias training and
would produce false "severe congestion" alerts.

**Preprocessing decision (to be implemented in Phase 2):** mask `speed <= 0` as missing, impute from the same
sensor's valid temporal neighbours (forward/backward/interpolation within a bounded window), and record the masking
in the processed-data quality report. No value will be invented from random noise.

---

## 6. Sensor graph and coordinates (real, not invented)

| Artifact | Measured value |
|---|---|
| `sensor_locations.csv` rows / unique physical IDs | 207 / 207 |
| Columns | `sensor_id`, `latitude`, `longitude` (WGS84) |
| Latitude range | 34.04301 – 34.22164 °N |
| Longitude range | −118.53680 – −118.18290 °W |
| `adj_mx.npy` shape / dtype | (207, 207) / float32 |
| Non-zero adjacency entries | 1,722 |
| `adj_mx_mapping.json` sensor IDs | 207, in the same order as `sensor_locations.csv` |

These are genuine Los Angeles sensor coordinates from the dataset repository. They will be used for the
congestion map and (if a GNN is added) for the graph structure. No coordinates are fabricated.
METR-LA results must never be presented as predictions for any other city.

---

## 7. Attribution

```bibtex
@inproceedings{li2018dcrnn_traffic,
  title={{Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting}},
  author={Li, Yaguang and Yu, Rose and Shahabi, Cyrus and Liu, Yan},
  booktitle={International Conference on Learning Representations},
  year={2018}
}
```

MIT License — see https://github.com/liyaguang/DCRNN/blob/master/LICENSE.

---

## 8. Phase 1 verification

Command: `python -m pytest tests/test_data_collection.py -v`

Result: **5 passed** (manifest/provenance, SHA-256 + size integrity, parquet schema and row counts,
chronological/duplicate/quality checks, sensor graph consistency). Machine-readable details are in
`data/external/dataset_inspection.json` and `data/raw/dataset_manifest.json`.
