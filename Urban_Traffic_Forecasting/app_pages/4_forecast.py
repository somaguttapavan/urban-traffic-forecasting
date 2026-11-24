"""Speed forecast: run the trained LSTM and inspect +30/+60 minute outputs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend import prediction_service
from frontend import components, data_access

st.title("Los Angeles speed forecast (+30 / +60 min)")
st.caption(
    "METR-LA, Los Angeles County (2012) · the trained LSTM uses 60 minutes of real history to "
    "predict speed at +30 and +60 minutes for all 207 sensors."
)

bounds = data_access.dataset_bounds()
default_index = prediction_service.default_reference_index()

with st.container(border=True):
    st.subheader("Forecast settings")
    reference_index = st.slider(
        "Reference time (timeline index)",
        min_value=11,
        max_value=bounds["steps"] - 1,
        value=default_index,
        step=1,
        help="The model consumes the 12 five-minute steps ending at this index.",
    )
    run = st.button("Run forecast", type="primary", icon=":material/play_arrow:")

summary = data_access.forecast_summary(reference_index)
table = data_access.forecast_table(reference_index)

with st.container(border=True):
    st.subheader("Forecast result")
    st.caption(
        f"Reference: {summary['reference_timestamp']} · model: {summary['model_name']} · "
        f"sensors: {summary['sensors']}"
    )
    for horizon in (30, 60):
        info = summary["congestion"][str(horizon)]
        components.metric_cards(
            [
                {
                    "label": f"+{horizon} min mean speed",
                    "value": f"{info['mean_speed_mph']:.2f} mph",
                },
                {
                    "label": f"+{horizon} min free flow",
                    "value": f"{info['percentages']['free_flow']:.1f}%",
                },
                {
                    "label": f"+{horizon} min heavy+severe",
                    "value": (
                        f"{info['percentages']['heavy'] + info['percentages']['severe']:.1f}%"
                    ),
                },
                {
                    "label": f"+{horizon} min dominant",
                    "value": components.congestion_label(info["dominant_category"]),
                },
            ]
        )
    components.congestion_legend()

with st.container(border=True):
    st.subheader("Predicted vs observed speed")
    compare = pd.DataFrame(
        {
            "sensor_id": table["sensor_id"],
            "predicted_30min": table["predicted_speed_30min_mph"],
            "actual_30min": table["actual_speed_30min_mph"],
        }
    ).set_index("sensor_id")
    st.bar_chart(
        compare.head(40),
        alt="Predicted versus observed +30 minute speed for the first 40 sensors",
    )
    st.caption(
        "Observed values exist only when the target timestamp is within the real dataset. "
        "The full 207-sensor comparison is in the table below."
    )

with st.container(border=True):
    st.subheader("All sensor predictions")
    st.dataframe(
        table,
        hide_index=True,
        alt="Forecast speed and congestion category for all 207 sensors",
        column_config={
            "predicted_speed_30min_mph": st.column_config.NumberColumn("+30 min (mph)", format="%.2f"),
            "predicted_speed_60min_mph": st.column_config.NumberColumn("+60 min (mph)", format="%.2f"),
            "actual_speed_30min_mph": st.column_config.NumberColumn("Actual +30 (mph)", format="%.2f"),
            "actual_speed_60min_mph": st.column_config.NumberColumn("Actual +60 (mph)", format="%.2f"),
        },
    )
    st.download_button(
        "Download predictions as CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_{reference_index}.csv",
        mime="text/csv",
        icon=":material/download:",
    )

with st.container(border=True):
    st.subheader("Inspect one sensor")
    selected_sensor = st.selectbox("Sensor", options=table["sensor_id"].tolist(), index=0)
    detail = data_access.forecast_sensor_detail(reference_index, int(selected_sensor))
    st.table({key: str(value) for key, value in detail.items()})

with st.container(border=True):
    st.subheader("Persist this forecast")
    st.caption("Saves 207 predictions per horizon to the traffic_predictions table in PostgreSQL.")
    if st.button(
        "Save 414 predictions to database",
        type="secondary",
        icon=":material/save:",
        disabled=not run,
    ):
        result = prediction_service.forecast(reference_index=reference_index, persist=True)
        st.success(
            f"Saved {len(result.persisted_prediction_ids[30])} +30-min and "
            f"{len(result.persisted_prediction_ids[60])} +60-min rows."
        )
    if not run:
        st.caption("Click **Run forecast** above to enable saving.")

st.caption("Forecasts are produced from the promoted production checkpoint, not from invented values.")
