"""Congestion analysis: speed-derived categories across the real network."""

from __future__ import annotations

import streamlit as st

from backend import congestion_service
from frontend import components, data_access

st.title("Los Angeles congestion analysis")
st.caption(
    "Congestion categories are derived from real predicted or observed speeds using "
    "configurable thresholds. METR-LA does not include an official congestion label."
)

with st.container(border=True):
    st.subheader("How categories are defined")
    components.congestion_legend()

bounds = data_access.dataset_bounds()
max_index = bounds["steps"] - 1
with st.container(border=True):
    st.subheader("Select a window")
    start, end = st.slider(
        "Timeline index range",
        min_value=0,
        max_value=max_index,
        value=(max(0, max_index - 2_000), max_index),
        step=1,
    )
    step = max(1, (end - start) // 250)
    st.caption(f"Sampling every {step} five-minute steps for the chart below.")

counts = data_access.congestion_counts(start, end + 1, step)
with st.container(border=True):
    st.subheader("Congestion over time")
    st.area_chart(
        counts.set_index("timestamp"),
        alt="Number of sensors in each congestion category over the selected window",
    )
    st.caption("Counts out of 207 sensors at each sampled timestamp.")

    latest = counts.iloc[-1]
    components.metric_cards(
        [
            {
                "label": congestion_service.CATEGORY_LABELS[category],
                "value": f"{int(latest[category])} sensors",
            }
            for category in congestion_service.CATEGORIES
        ]
    )

with st.container(border=True):
    st.subheader("Forecast congestion")
    st.caption(
        "Use the Speed forecast page to see congestion categories for predicted speeds "
        "at +30 and +60 minutes, including a full per-sensor table."
    )

st.caption(
    "Thresholds come from .env and can be changed there; they are illustrative, not "
    "an official classification of Los Angeles traffic."
)
