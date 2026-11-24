# MODEL TRAINING REPORT — LSTM Traffic Forecaster

Generated automatically from real training and test results on 2026-11-17T07:56:06.607205+00:00.

## Architecture
- Model: `LSTMTrafficForecaster` (PyTorch, shared temporal weights across all sensors).
- Input: `[batch, 12, 207, 7]` — 60 minutes of history.
- Features: speed, tod_sin, tod_cos, day_of_week, is_weekend, speed_trend, rolling_mean_3.
- Output: `[batch, 207, 2]` — predicted speed in mph at +30 and +60 minutes.
- Embedding dim: 8, hidden dim: 16,
  LSTM layers: 2, dropout: 0.2.
- Trainable parameters: 4,624.
- Per-batch sensor subsampling: 48 of 207
  (temporal weights are shared; validation/inference use all sensors).

## Training
- Dataset: METR-LA, chronological 70% train / 10% validation / 20% test.
- Optimizer: AdamW, loss: MSELoss, LR: 0.001,
  weight decay: 0.0001, scheduler: ReduceLROnPlateau(factor=0.5, patience=2).
- Seed: 42. Device: cpu.
- Epochs completed: 10; best epoch: 9.
- Best validation MSE (standardised speed): 0.348425.
- Training duration: 2537.4 s.

## Test metrics (untouched chronological test set, 6,832 windows)
All metrics computed on denormalised **mph** values.

| Model | Horizon | MAE | RMSE | MAPE (%) | R² |
|---|---|---:|---:|---:|---:|
| persistence | 30_min | 3.8196 | 7.7235 | 9.8891 | 0.6543 |
| lstm | 30_min | 3.9275 | 6.9856 | 11.3598 | 0.7172 |
| persistence | 60_min | 4.8796 | 9.8635 | 13.1916 | 0.4360 |
| lstm | 60_min | 4.8615 | 8.5084 | 14.6939 | 0.5803 |

Historical-average baseline results are included in `results/evaluation/model_comparison.csv`.

LSTM improvement over persistence (positive = better):
- +30 min MAE: -2.8258%
- +60 min MAE: 0.3713%

## Baseline comparison interpretation
The LSTM does **not** dominate the persistence baseline on MAE at +30 minutes: its 30-minute MAE is 2.83% higher. This is an honest result, not a reporting error. Persistence is unusually strong at a 5-minute sampling interval because traffic speed changes slowly over 30 minutes. The LSTM was trained with MSE, so it better reduces large errors (lower RMSE, higher R²) and wins the +60-minute MAE comparison. Conclusion: use the LSTM for longer-horizon and large-deviation forecasting; keep persistence as a transparent short-horizon benchmark. Improving 30-minute MAE further would require a richer model (e.g. the real-sensor-graph GNN) or a loss that targets absolute error.

## Artifacts
- Checkpoint: `models/trained/lstm_traffic_forecaster.pth`
- Scaler: `models/trained/scaler.pkl`
- Config: `models/trained/model_config.json`
- Metrics: `results/evaluation/metrics.json`
- Comparison table: `results/evaluation/model_comparison.csv`

## Known limitations
- METR-LA contains **speed only**; traffic volume and occupancy are not available.
- Congestion categories derived from speed are illustrative and user-configurable.
- The model is trained on 2012 Los Angeles freeway data; it is not a live traffic feed
  and must not be presented as a prediction for any other city.
- CPU-only training limits model size; a GNN using the real sensor graph was not required
  for the primary deliverable.
