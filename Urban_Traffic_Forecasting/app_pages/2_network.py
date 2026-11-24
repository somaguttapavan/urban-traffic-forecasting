"""Network maps: real India (Bangalore) areas first, then real LA sensors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from backend import congestion_service
from frontend import components, data_access

st.title("Los Angeles sensor network map")
st.caption(
    "India is the first preference: the real Bangalore areas are shown first. "
    "Switch to Los Angeles to see the 207 real METR-LA sensors at a 5-minute "
    "timestamp. Both views use real coordinates and real values."
)

region = st.segmented_control(
    "Region",
    options=["India (Bangalore)", "Los Angeles (METR-LA)"],
    default="India (Bangalore)",
    key="live_network_region",
)

if region == "India (Bangalore)":
    components.india_network_map_panel()

    with st.container(border=True):
        components.section(
            "Areas in the real dataset",
            "The original CSV has no coordinates, so these 8 points use real "
            "OpenStreetMap locations for the named areas. Colours are the real "
            "mean Congestion Level from the CSV — daily data, not a forecast.",
        )
        mapped = data_access.india_mapped_areas()
        st.dataframe(
            mapped[
                [
                    "area",
                    "latitude",
                    "longitude",
                    "observations",
                    "mean_congestion_index",
                    "band",
                ]
            ].rename(
                columns={
                    "area": "Area",
                    "latitude": "Latitude (OSM)",
                    "longitude": "Longitude (OSM)",
                    "observations": "CSV rows",
                    "mean_congestion_index": "Mean congestion",
                    "band": "Band",
                }
            ).round({"Latitude (OSM)": 5, "Longitude (OSM)": 5, "Mean congestion": 1}),
            hide_index=True,
            width="stretch",
            alt="Real Bangalore areas with OSM coordinates and real mean congestion",
        )
    st.caption(
        "This is supplementary daily data, NOT a traffic-sensor network and NOT "
        "a +30/+60-minute forecast. See INDIA_DATASETS_EVALUATION.md."
    )
else:
    st.caption(
        "A historical snapshot of all 207 Los Angeles sensors. Pick a 5-minute "
        "timestamp; colors show speed-derived congestion categories."
    )

    bounds = data_access.dataset_bounds()
    max_index = bounds["steps"] - 1
    default_index = max(11, max_index - 6)  # near the end of the real timeline

    with st.container(border=True):
        st.subheader("Choose a moment")
        reference_index = st.slider(
            "Timeline index",
            min_value=11,
            max_value=max_index,
            value=default_index,
            step=1,
            help="Each step is 5 minutes. The full range is real METR-LA data.",
        )
        st.caption(
            f"Index {reference_index} of {max_index} (5-minute steps from the dataset start)."
        )

    snap = data_access.snapshot(reference_index)
    with st.container(border=True):
        st.subheader("Network summary")
        components.metric_cards(
            [
                {"label": "Mean speed", "value": f"{snap['mean_speed_mph']:.2f} mph"},
                {"label": "Median speed", "value": f"{snap['median_speed_mph']:.2f} mph"},
                {"label": "Slowest sensor", "value": f"{snap['min_speed_mph']:.2f} mph"},
                {"label": "Fastest sensor", "value": f"{snap['max_speed_mph']:.2f} mph"},
                {"label": "Outage sensors", "value": f"{snap['outage_sensors']}"},
            ]
        )
        st.caption(f"Reference time: {snap['timestamp']}")

    locations = data_access.sensor_locations()
    speeds_frame = pd.DataFrame(
        {
            "sensor_id": np.asarray(snap["sensor_ids"], dtype=np.int64),
            "speed_mph": np.asarray(snap["speeds_mph"], dtype=float),
        }
    )
    # Align by physical sensor id: DB rows are sorted by id, the speed matrix is node-ordered.
    map_frame = locations.merge(speeds_frame, on="sensor_id", how="inner")
    map_frame["congestion"] = congestion_service.classify_speeds(map_frame["speed_mph"])
    map_frame["color"] = [
        congestion_service.CATEGORY_COLORS[value] for value in map_frame["congestion"]
    ]

    with st.container(border=True):
        st.subheader("Sensor network map")
        st.map(
            map_frame,
            latitude="latitude",
            longitude="longitude",
            color="color",
            size=180,
            zoom=9,
            alt="Map of 207 Los Angeles traffic sensors colored by speed-derived congestion level",
        )
        components.congestion_legend()

    counts = congestion_service.distribution(map_frame["speed_mph"])
    count_frame = pd.DataFrame(
        {
            "Category": [
                congestion_service.CATEGORY_LABELS[key] for key in congestion_service.CATEGORIES
            ],
            "Sensors": [counts[key] for key in congestion_service.CATEGORIES],
        }
    )
    with st.container(border=True):
        st.subheader("Congestion breakdown")
        st.bar_chart(
            count_frame.set_index("Category")["Sensors"],
            alt="Count of sensors in each congestion category at the selected time",
        )
        st.caption("Categories are configurable speed thresholds, not official METR-LA labels.")

    st.caption(
        "Outage cells in the source data are shown as causally imputed speeds and never "
        "as 0 mph. This is historical data, not a live traffic feed."
    )
