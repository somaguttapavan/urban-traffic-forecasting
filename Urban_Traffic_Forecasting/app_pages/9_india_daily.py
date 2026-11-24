"""Supplementary India (Bangalore) daily traffic — real data, clearly labelled.

This page reads the verified Kaggle CSV in data/raw/india/. It shows DAILY
aggregates only. It is not part of the +30/+60-minute LSTM forecast.
"""

from __future__ import annotations

import streamlit as st

from frontend import components, data_access

summary = data_access.india_daily_summary()
manifest = data_access.india_source_manifest()

components.dashboard_header(
    "India · Bangalore traffic (preferred source)",
    "Real Kaggle data · first in navigation and source preference · "
    "daily resolution",
    [
        {"label": "Real rows", "value": f"{summary['rows']:,}"},
        {"label": "Days", "value": f"{summary['n_days']:,}"},
        {"label": "Areas", "value": str(summary["n_areas"])},
        {"label": "Roads / junctions", "value": str(summary["n_roads"])},
        {"label": "Mean speed", "value": f"{summary['mean_speed']:.1f} (as supplied)"},
    ],
)

st.warning(
    "India is the **first-preference source** in the downloader (`--source auto` "
    "tries India first) and the first page here. This real dataset has one row "
    "per road per **day** and no time-of-day field, so it cannot support a genuine "
    "+30/+60-minute forecast. A **separate, clearly labelled next-day India model** "
    "now provides full feature parity; the India rows stay out of the METR-LA "
    "LSTM, its PostgreSQL observation tables and all METR-LA metrics. "
    "See INDIA_DATASETS_EVALUATION.md.",
    icon=":material/info:",
)
st.caption(
    f"Source: {manifest['kaggle_handle']} · {manifest['license']} · "
    f"{summary['first_date']} to {summary['last_date']} · "
    f"resolution: {summary['resolution']}"
)

with st.container(border=True):
    st.markdown("**All India features**")
    st.caption(
        "Every Los Angeles feature has an India equivalent, with the honest "
        "next-day horizon where the source is daily-only:"
    )
    st.markdown(
        "[Next-day forecast](/india_forecast) · "
        "[Observations](/india_observations) · "
        "[Congestion analysis](/india_congestion) · "
        "[Model performance](/india_model_performance) · "
        "[Data quality](/india_data_quality) · "
        "[Database & system](/india_database)",
        help="India feature parity pages",
    )
    st.caption(
        "Looking for the short-horizon forecast? The real +30 / +60-minute speed "
        "forecast uses the METR-LA Los Angeles data (the India CSV is daily-only):"
    )
    st.markdown(
        "[**Open the Los Angeles speed forecast (+30 / +60 min)**](/forecast)",
        help="The real METR-LA forecast page",
    )

map_col, table_col = st.columns([1.6, 1], gap="medium")
with map_col:
    components.india_network_map_panel()
with table_col:
    with st.container(border=True):
        components.section("Areas on the map", "Measured from the same real CSV")
        mapped = data_access.india_mapped_areas()
        st.dataframe(
            mapped[["area", "mean_congestion_index", "band"]].rename(
                columns={
                    "area": "Area",
                    "mean_congestion_index": "Mean congestion",
                    "band": "Band",
                }
            ).round({"Mean congestion": 1}),
            hide_index=True,
            width="stretch",
            alt="Real mean congestion by Bangalore area, matching the map colours",
        )

areas = data_access.india_area_names()
selected_area = st.segmented_control(
    "Area",
    options=["All areas", *areas],
    default="All areas",
)

with st.container(border=True):
    components.section(
        "Daily mean speed",
        "Measured from the real daily rows — not a short-horizon forecast.",
    )
    trend = data_access.india_daily_trend(selected_area)
    st.line_chart(
        trend.set_index("Date")[["mean_speed_mph"]],
        alt=f"Daily mean speed in Bangalore for {selected_area}",
        height=320,
    )

with st.container(border=True):
    components.section("Average speed by area")
    area_table = data_access.india_area_summary()
    st.bar_chart(
        area_table.set_index("Area Name")[["mean_speed_mph"]],
        alt="Average reported speed by Bangalore area",
        height=300,
    )
    st.dataframe(
        area_table,
        hide_index=True,
        width="stretch",
        alt="Area summary table with observation counts and mean congestion index",
    )

with st.container(border=True):
    components.section("Highest-speed roads / junctions (top 15)")
    st.dataframe(
        data_access.india_road_summary(15),
        hide_index=True,
        width="stretch",
        alt="Top roads by reported mean speed",
    )

with st.expander("Source and verification details"):
    st.json(manifest)
    st.caption(
        "Values are read unchanged from the downloaded CSV. No observations, "
        "coordinates or metrics on this page were fabricated."
    )
