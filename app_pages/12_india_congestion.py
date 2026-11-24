"""India congestion analysis — the real 0-100 Congestion Level in the CSV."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend import india_service
from frontend import components, data_access

st.title("India congestion analysis")
st.caption(
    "Uses the real Congestion Level supplied with each daily Bangalore row "
    "(0-100). No speed-derived threshold from the Los Angeles dataset is reused."
)

aggregates = data_access.india_area_day_aggregates()
bands = aggregates["mean_congestion_index"].map(
    lambda value: india_service.congestion_band(float(value))[1]
)
counts = bands.value_counts()
summary = data_access.india_daily_summary()

components.dashboard_header(
    "Congestion level · Bangalore",
    f"{summary['first_date']} to {summary['last_date']} · real daily area-day values",
    [
        {"label": "Mean congestion", "value": f"{aggregates['mean_congestion_index'].mean():.2f}"},
        {"label": "Max observed", "value": f"{aggregates['mean_congestion_index'].max():.2f}"},
        {"label": "Area-day values", "value": f"{len(aggregates):,}"},
        {"label": "Most common band", "value": str(counts.idxmax())},
    ],
)

with st.container(border=True):
    components.section("Presentation bands", "Applied to the real congestion index")
    components.india_congestion_legend()

with st.container(border=True):
    components.section("Distribution of real daily area-day values")
    st.bar_chart(counts, alt="Distribution of real India congestion bands", height=300)
    st.dataframe(
        pd.DataFrame({"Band": counts.index, "Area-days": counts.values}),
        hide_index=True,
        width="content",
        alt="Real counts per congestion band",
    )

with st.container(border=True):
    components.section("Congestion by area", "Ranked by the real mean Congestion Level")
    area_table = data_access.india_area_summary().sort_values(
        "mean_congestion_index", ascending=False
    )
    st.bar_chart(
        area_table.set_index("Area Name")[["mean_congestion_index"]],
        alt="Real mean congestion index by Bangalore area",
        height=320,
    )
    st.dataframe(
        area_table,
        hide_index=True,
        width="stretch",
        alt="Real congestion summary by area",
    )

areas = data_access.india_area_names()
selected = st.segmented_control(
    "Area for the congestion trend",
    options=["All areas", *areas],
    default="All areas",
    key="india_congestion_area",
)

with st.container(border=True):
    components.section("Congestion over time", "Daily mean of the real reported values")
    trend = data_access.india_daily_trend(selected)
    st.area_chart(
        trend.set_index("Date")[["mean_congestion_index"]],
        alt=f"Real daily congestion index for {selected}",
        height=320,
    )

with st.container(border=True):
    components.section("Highest-congestion roads / junctions (top 15)")
    roads = data_access.india_road_summary(15).sort_values(
        "mean_congestion_index", ascending=False
    )
    st.dataframe(
        roads,
        hide_index=True,
        width="stretch",
        alt="Real road-level congestion summary",
    )

st.caption(
    "For the separate next-day speed model's congestion labels, see "
    "[**India forecast**](/india_forecast). Those labels use a documented "
    "speed/congestion fit; the values on this page are the real CSV index."
)
