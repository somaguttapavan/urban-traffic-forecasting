"""Overview landing dashboard: navy KPI row, charts and a live-style map panel."""

from __future__ import annotations

import streamlit as st

from frontend import components, data_access

bounds = data_access.dataset_bounds()
status = data_access.system_status()
headline = data_access.headline_metrics()

components.dashboard_header(
    "Los Angeles traffic forecasting",
    "Real METR-LA speeds (Los Angeles County, 2012) · trained LSTM · +30 and +60 minute forecasts",
    [
        {"label": "Sensors", "value": f"{bounds['n_sensors']}"},
        {"label": "5-minute steps", "value": f"{bounds['steps']:,}"},
        {"label": "Test windows", "value": f"{headline['test_windows']:,}"},
        {"label": "DB observations", "value": f"{status['database_tables']['observations']:,}"},
        {"label": "Model parameters", "value": f"{status['model']['parameter_count']:,}"},
    ],
)

components.data_provenance_note()

left, right = st.columns([1.7, 1], gap="medium")

with left:
    with st.container(border=True):
        components.section(
            "Measured test-set performance",
            "MAE / RMSE in mph, R² unitless · read from results/evaluation/metrics.json",
        )
        components.metric_cards(
            [
                {"label": "+30 min MAE", "value": f"{headline['lstm_30min_mae']:.3f}"},
                {"label": "+60 min MAE", "value": f"{headline['lstm_60min_mae']:.3f}"},
                {"label": "+30 min R²", "value": f"{headline['lstm_30min_r2']:.4f}"},
                {"label": "+60 min R²", "value": f"{headline['lstm_60min_r2']:.4f}"},
            ]
        )
        if not headline["lstm_beats_persistence_on_30min_mae"]:
            st.warning(
                "Honest result: persistence has a slightly lower +30-minute MAE "
                f"({headline['persistence_30min_mae']:.3f} vs "
                f"{headline['lstm_30min_mae']:.3f} mph). The LSTM wins on RMSE/R² "
                "at both horizons and on +60-minute MAE.",
                icon=":material/info:",
            )

    with st.container(border=True):
        components.section("Model comparison", "Lower MAE is better · real held-out test set")
        comparison = data_access.comparison_table()
        comparison = comparison[comparison["horizon"].isin(["30_min", "60_min"])]
        pivot = comparison.pivot(index="model", columns="horizon", values="mae")
        pivot = pivot.rename(columns={"30_min": "+30 min", "60_min": "+60 min"})
        st.bar_chart(pivot, alt="MAE by model and forecast horizon", height=260)

    with st.container(border=True):
        components.section("How the system works")
        st.markdown(
            """
            1. **Data** — METR-LA: 207 Los Angeles freeway sensors, March–June 2012,
               SHA-256 verified.
            2. **Preprocessing** — zero-speed outages masked and causally imputed;
               scaler fitted on training data only; chronological 70/10/20 split.
            3. **Model** — shared-weight PyTorch LSTM using 60 minutes of history to
               predict +30 and +60 minutes for all 207 sensors.
            4. **Evaluation** — persistence and historical-average baselines on the
               untouched chronological test set.
            5. **Storage** — sensors, observations, predictions and metrics in PostgreSQL.
            6. **Dashboard** — every page calls the backend services; no numbers invented.
            """
        )

with right:
    components.network_map_panel()
    with st.container(border=True):
        components.section("Dataset window")
        st.markdown(
            f"**{bounds['first_timestamp']}**  \n→ **{bounds['last_timestamp']}**  \n\n"
            f"Sampling: {bounds['sampling_interval_minutes']} minutes · "
            f"{bounds['n_sensors']} fixed sensors."
        )

st.caption(
    "Use the sidebar to explore the network, observations, forecasts, congestion, "
    "model performance, data quality, database and the supplementary India data."
)
