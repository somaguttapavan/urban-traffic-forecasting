"""India historical observations — real daily rows and their database copies."""

from __future__ import annotations

import streamlit as st

from frontend import components, data_access

st.title("India historical observations")
st.caption(
    "Real Kaggle daily rows for Bangalore · one record per road per day · "
    "no time-of-day field · no interpolated or invented observations"
)

summary = data_access.india_daily_summary()
counts = data_access.india_db_counts()
manifest = data_access.india_source_manifest()

components.dashboard_header(
    "Observed daily traffic",
    f"{summary['first_date']} to {summary['last_date']} · {summary['resolution']}",
    [
        {"label": "Real CSV rows", "value": f"{summary['rows']:,}"},
        {"label": "Area-day rows", "value": f"{counts['observations']:,}"},
        {"label": "Areas", "value": str(summary["n_areas"])},
        {"label": "Roads / junctions", "value": str(summary["n_roads"])},
        {"label": "Mean speed (as supplied)", "value": f"{summary['mean_speed']:.2f}"},
    ],
)

st.info(
    "These are actual reported daily values from the verified CSV, copied into "
    "the separate `india_daily_observations` table. They are not METR-LA "
    "observations and never enter the +30/+60-minute model.",
    icon=":material/info:",
)

areas = data_access.india_area_names()
selected = st.segmented_control(
    "Area for the daily series",
    options=["All areas", *areas],
    default="All areas",
    key="india_observation_area",
)

with st.container(border=True):
    components.section(
        "Daily mean speed and congestion",
        "Measured from the real rows for the selected area",
    )
    trend = data_access.india_daily_trend(selected)
    st.line_chart(
        trend.set_index("Date")[["mean_speed_mph", "mean_congestion_index"]],
        alt=f"Real daily mean speed and congestion in Bangalore ({selected})",
        height=340,
    )
    st.caption(f"{len(trend):,} real daily records shown · last date {trend['Date'].max().date()}")

with st.container(border=True):
    components.section("Area-day aggregates", "Averaged over all roads reporting in each area/day")
    aggregates = data_access.india_area_day_aggregates()
    st.dataframe(
        aggregates.rename(
            columns={
                "area": "Area", "date": "Date", "observations": "Road reports",
                "mean_speed_mph": "Mean speed", "mean_congestion_index": "Mean congestion",
            }
        ).round({"Mean speed": 2, "Mean congestion": 2}),
        hide_index=True,
        width="stretch",
        height=360,
        alt="Real India area-day aggregates used by the next-day model",
    )

with st.container(border=True):
    components.section("Road / junction observations", "Top 15 roads by mean reported speed")
    st.dataframe(
        data_access.india_road_summary(15),
        hide_index=True,
        width="stretch",
        alt="Real road-level observation summary",
    )

with st.container(border=True):
    components.section("Stored in PostgreSQL", "Rows read back from the separate India table")
    recent = data_access.india_recent_observations(200)
    st.dataframe(
        recent.rename(
            columns={
                "area": "Area", "date": "Date", "observations": "Road reports",
                "mean_speed_mph": "Mean speed", "mean_congestion_index": "Mean congestion",
            }
        ).round({"Mean speed": 2, "Mean congestion": 2}),
        hide_index=True,
        width="stretch",
        height=320,
        alt="India observations read back from PostgreSQL",
    )

with st.expander("Source and verification details"):
    st.json(manifest)
    st.caption("Every value on this page is read unchanged from the verified CSV or its database copy.")
