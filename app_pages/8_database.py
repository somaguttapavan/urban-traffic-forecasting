"""Database & system: PostgreSQL tables, import report and stored predictions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.services import list_predictions, training_history
from frontend import components, data_access

st.title("Los Angeles database & system")
st.caption("Live view of the PostgreSQL persistence layer and the promoted model artifact.")

status = data_access.system_status()
with st.container(border=True):
    st.subheader("Connection and model")
    components.metric_cards(
        [
            {"label": "Database", "value": status["database"]},
            {"label": "Sensors", "value": f"{status['database_tables']['sensors']:,}"},
            {"label": "Observations", "value": f"{status['database_tables']['observations']:,}"},
            {"label": "Predictions", "value": f"{status['database_tables']['predictions']:,}"},
            {"label": "Model", "value": status["model"]["model_name"]},
        ]
    )
    st.caption("Connection string omits credentials; see .env for local configuration.")

with st.container(border=True):
    st.subheader("Tables")
    st.table(
        {
            "Table": [
                "traffic_sensors",
                "traffic_observations",
                "traffic_predictions",
                "model_training_runs",
                "model_metrics",
            ],
            "Purpose": [
                "207 real sensor IDs and Los Angeles coordinates",
                "Real speeds at 30-minute resolution (outages NULL)",
                "Saved +30/+60 forecasts with congestion labels",
                "Measured training runs and loss values",
                "Per-horizon MAE, RMSE, MAPE and R²",
            ],
        },
        border="horizontal",
        width="content",
    )

report = data_access.database_import_report()
with st.container(border=True):
    st.subheader("Bulk import report")
    st.json(report)

with st.container(border=True):
    st.subheader("Stored forecasts")
    rows = list_predictions(limit=500)
    if rows:
        frame = pd.DataFrame(rows)
        st.dataframe(
            frame,
            hide_index=True,
            alt="Predictions saved in the traffic_predictions table",
            column_config={
                "predicted_speed": st.column_config.NumberColumn("Predicted speed (mph)", format="%.2f"),
            },
        )
    else:
        st.info(
            "No forecasts have been saved yet. Use the Save button on the Speed forecast page.",
            icon=":material/info:",
        )

with st.container(border=True):
    st.subheader("Stored training history")
    history = pd.DataFrame(training_history())
    st.dataframe(
        history,
        hide_index=True,
        alt="Measured training runs stored in PostgreSQL",
    )

st.caption(
    "Bulk inserts use a staging table with ON CONFLICT DO NOTHING, so repeated imports "
    "never duplicate (sensor, timestamp) observations."
)
