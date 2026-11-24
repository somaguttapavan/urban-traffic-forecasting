"""Historical observations: real per-sensor and network speed time series."""

from __future__ import annotations

import streamlit as st

from backend import traffic_service
from frontend import components, data_access

st.title("Los Angeles historical observations")
st.caption("Explore the real METR-LA speed series and the rows imported into PostgreSQL.")

components.data_provenance_note()

bounds = data_access.dataset_bounds()
max_index = bounds["steps"] - 1
sensor_ids = traffic_service.sensor_ids()

with st.container(border=True):
    st.subheader("Select a window")
    selected_sensor = st.selectbox(
        "Sensor",
        options=sensor_ids,
        index=0,
        help="Physical METR-LA sensor identifier.",
    )
    start, end = st.slider(
        "Timeline index range",
        min_value=0,
        max_value=max_index,
        value=(max(0, max_index - 500), max_index),
        step=1,
    )
    st.caption(
        f"{end - start + 1} five-minute steps selected. "
        "Speed values are imputed only where real zero-speed outages occurred."
    )

sensor_frame = data_access.sensor_series(selected_sensor, start, end + 1)
with st.container(border=True):
    st.subheader(f"Sensor {selected_sensor} — observed speed")
    st.line_chart(
        sensor_frame.set_index("timestamp")["speed_mph"],
        alt=f"Observed speed over time for sensor {selected_sensor}",
    )
    st.caption(
        f"Imputed steps: {int(sensor_frame['is_imputed'].sum())} of {len(sensor_frame)}. "
        "Imputation uses only past observations or training-period medians."
    )

network_frame = data_access.network_series(start, end + 1, step=max(1, (end - start) // 200))
with st.container(border=True):
    st.subheader("Network mean speed")
    st.line_chart(
        network_frame.set_index("timestamp")[["mean_speed_mph", "median_speed_mph"]],
        alt="Network-wide mean and median speed over the selected window",
    )
    st.caption("Mean and median across all 207 sensors at each sampled timestamp.")

with st.container(border=True):
    st.subheader("Rows stored in PostgreSQL")
    db_range = data_access.db_observation_range()
    components.metric_cards(
        [
            {"label": "Imported observations", "value": f"{db_range['observation_count']:,}"},
            {"label": "Resolution", "value": f"{db_range['resolution_minutes']} min"},
            {"label": "First", "value": str(db_range["first_timestamp"])[:10]},
            {"label": "Last", "value": str(db_range["last_timestamp"])[:10]},
        ]
    )
    recent = data_access.recent_observations(limit=200)
    st.dataframe(
        recent,
        hide_index=True,
        alt="Most recent observations imported into PostgreSQL",
        column_config={
            "observed_speed": st.column_config.NumberColumn("Observed speed (mph)", format="%.2f"),
        },
    )
    st.caption("Null observed_speed marks a real outage cell, never a 0 mph reading.")
