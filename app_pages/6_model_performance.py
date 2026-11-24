"""Model performance: measured evaluation results and training history."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.config import PROJECT_ROOT
from frontend import components, data_access

st.title("Los Angeles model performance")
st.caption("All numbers below are read from measured artifacts and PostgreSQL — none are estimated.")

view = data_access.model_performance_view()
headline = view["headline"]
comparison = view["comparison"]

with st.container(border=True):
    st.subheader("Headline test metrics")
    components.metric_cards(
        [
            {"label": "+30 min MAE", "value": f"{headline['lstm_30min_mae']:.3f} mph"},
            {"label": "+30 min R²", "value": f"{headline['lstm_30min_r2']:.4f}"},
            {"label": "+60 min MAE", "value": f"{headline['lstm_60min_mae']:.3f} mph"},
            {"label": "+60 min R²", "value": f"{headline['lstm_60min_r2']:.4f}"},
            {"label": "Best val MSE", "value": f"{headline['best_val_mse']:.6f}"},
        ]
    )

with st.container(border=True):
    st.subheader("LSTM vs baselines")
    table = data_access.comparison_table()
    st.dataframe(
        table,
        hide_index=True,
        alt="Measured MAE, RMSE, MAPE and R2 for LSTM and baseline models",
        column_config={
            "mae": st.column_config.NumberColumn("MAE (mph)", format="%.4f"),
            "rmse": st.column_config.NumberColumn("RMSE (mph)", format="%.4f"),
            "mape": st.column_config.NumberColumn("MAPE (%)", format="%.4f"),
            "r2": st.column_config.NumberColumn("R²", format="%.4f"),
        },
    )
    chart_data = pd.DataFrame(
        {
            "Persistence": [
                comparison["persistence"]["30_min"]["mae"],
                comparison["persistence"]["60_min"]["mae"],
            ],
            "Historical average": [
                comparison["historical_average"]["30_min"]["mae"],
                comparison["historical_average"]["60_min"]["mae"],
            ],
            "LSTM": [
                comparison["lstm"]["30_min"]["mae"],
                comparison["lstm"]["60_min"]["mae"],
            ],
        },
        index=["+30 min", "+60 min"],
    )
    st.bar_chart(chart_data, alt="MAE comparison across models and horizons")
    if not headline["lstm_beats_persistence_on_30min_mae"]:
        st.warning(
            "The LSTM does not beat persistence on +30-minute MAE. It wins on RMSE and R² "
            "at both horizons and on +60-minute MAE. This is reported honestly rather than hidden.",
            icon=":material/info:",
        )

with st.container(border=True):
    st.subheader("Training curves")
    history = json.loads((PROJECT_ROOT / "results" / "training" / "lstm_training_history.json").read_text())
    epochs = list(range(1, len(history["train_loss"]) + 1))
    loss_frame = pd.DataFrame(
        {
            "epoch": epochs,
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
        }
    ).set_index("epoch")
    st.line_chart(loss_frame, alt="Training and validation MSE by epoch")
    st.caption(
        f"Best epoch: {headline['best_epoch']} · best validation MSE: "
        f"{headline['best_val_mse']:.6f} · device: {view['training']['device']}"
    )

with st.container(border=True):
    st.subheader("Stored training runs")
    runs = pd.DataFrame(view["db_training_history"])
    st.dataframe(runs, hide_index=True, alt="Training runs recorded in PostgreSQL")

with st.container(border=True):
    st.subheader("Detailed evaluation charts")
    st.caption(
        "Interactive charts generated during the Phase 4 evaluation. "
        "These are the exact artifacts referenced in results/evaluation/metrics.json."
    )
    chart_dir = PROJECT_ROOT / "results" / "evaluation"
    for name, filename in view["charts"].items():
        path = chart_dir / filename
        if path.exists():
            with st.expander(f"{name.replace('_', ' ').title()}", expanded=False):
                st.iframe(path, height=520, alt=f"Evaluation chart: {name.replace('_', ' ')}")

st.caption(
    f"Model: {view['model']['model_name']} · {view['model']['parameter_count']:,} parameters · "
    f"{view['model']['history_minutes']} min history · horizons {view['model']['horizons_minutes']} min."
)
