"""Small reusable Streamlit UI helpers (native elements only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from backend import congestion_service, india_service
from frontend import data_access


def metric_cards(items: list[dict[str, Any]]) -> None:
    """Render a responsive row of bordered metric cards."""
    with st.container(horizontal=True):
        for item in items:
            st.metric(
                label=item["label"],
                value=item["value"],
                delta=item.get("delta"),
                delta_description=item.get("delta_description"),
                border=True,
                height="stretch",
            )


def dashboard_header(title: str, caption: str, kpis: list[dict[str, Any]]) -> None:
    """Consistent navy-dashboard header: title, caption and a dense KPI card row."""
    st.title(title)
    st.caption(caption)
    with st.container(border=True):
        metric_cards(kpis)


def network_map_panel(
    reference_index: int | None = None,
    height_note: str | None = None,
    region_toggle: bool = True,
) -> None:
    """Right-side "Sensor network" panel.

    Defaults to the real India (Bangalore) map — India is the first preference.
    Switching to Los Angeles shows the real 207 METR-LA sensors on their real
    PostgreSQL coordinates, coloured by speed category. No coordinate, speed or
    congestion value is invented in either mode.
    """
    if region_toggle:
        region = st.segmented_control(
            "Map region",
            options=["India (Bangalore)", "Los Angeles (METR-LA)"],
            default="India (Bangalore)",
            key="network_map_region",
        )
    else:
        region = "Los Angeles (METR-LA)"

    if region == "India (Bangalore)":
        india_network_map_panel()
        return

    if reference_index is None:
        bounds = data_access.dataset_bounds()
        reference_index = max(11, bounds["steps"] - 7)
    snap = data_access.snapshot(reference_index)
    locations = data_access.sensor_locations()
    speeds = pd.DataFrame(
        {
            "sensor_id": np.asarray(snap["sensor_ids"], dtype=np.int64),
            "speed_mph": np.asarray(snap["speeds_mph"], dtype=float),
        }
    )
    frame = locations.merge(speeds, on="sensor_id", how="inner")
    frame["congestion"] = congestion_service.classify_speeds(frame["speed_mph"])
    frame["color"] = [congestion_service.CATEGORY_COLORS[key] for key in frame["congestion"]]

    with st.container(border=True):
        st.subheader("Sensor network")
        st.caption(
            f"Real 5-minute snapshot · {snap['timestamp']}"
            if height_note is None
            else height_note
        )
        st.map(
            frame,
            latitude="latitude",
            longitude="longitude",
            color="color",
            size=150,
            zoom=9,
            alt="Map of real Los Angeles sensors coloured by speed-derived congestion",
        )
        congestion_legend()


def india_network_map_panel() -> None:
    """Bangalore map: 8 real areas at real OSM locations, coloured by the real
    mean congestion level measured from the supplementary CSV.

    This is NOT a traffic-sensor network and NOT a forecast — it is a geographic
    view of the real daily India dataset. Both the coordinates (OpenStreetMap,
    ODbL) and the values (the Kaggle CSV) are real and sourced in the UI.
    """
    frame = data_access.india_mapped_areas()
    source = data_access.india_coordinate_source()

    with st.container(border=True):
        st.subheader("India network map · Bangalore")
        st.caption(
            "8 real areas at their real OpenStreetMap locations · coloured by the "
            "real mean Congestion Level in the CSV (daily data, not a forecast)"
        )
        st.map(
            frame,
            latitude="latitude",
            longitude="longitude",
            color="color",
            size=400,
            zoom=10,
            alt="Map of 8 real Bangalore areas coloured by mean congestion level from the real CSV",
        )
        st.table(
            {
                "Congestion band": [band for _, _, band in india_service.CONGESTION_BANDS],
                "Mean Congestion Level": [">=85", "70-84", "55-69", "<55"],
            },
            border="horizontal",
            width="content",
        )
        st.caption(
            f"Area coordinates: {source['source']} ({source['licence']}, retrieved "
            f"{source['retrieved_on']}). Values: the verified Kaggle CSV."
        )


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title)
    if caption:
        st.caption(caption)


def congestion_label(category: str) -> str:
    return congestion_service.CATEGORY_LABELS.get(category, str(category))


def congestion_legend() -> None:
    """Show the configured speed thresholds as a compact table."""
    thresholds = congestion_service.threshold_breakdown()
    st.table(
        {
            "Category": [
                "Free flow",
                "Moderate",
                "Heavy",
                "Severe",
            ],
            "Speed range": [
                thresholds["free_flow"],
                thresholds["moderate"],
                thresholds["heavy"],
                thresholds["severe"],
            ],
        },
        border="horizontal",
        width="content",
    )
    st.caption(thresholds["source"])


def data_provenance_note() -> None:
    st.info(
        "All values come from the real METR-LA dataset (Los Angeles County, 2012) "
        "and the trained LSTM. Historical data is not a live traffic feed.",
        icon=":material/info:",
    )


def india_next_day_banner() -> None:
    """State the India forecast horizon honestly wherever it is shown."""
    st.info(
        "India forecast horizon: **next recorded day** (daily CSV, no time-of-day "
        "field). It is trained and evaluated separately from the METR-LA +30/+60 "
        "minute model. No sub-hourly India value is claimed.",
        icon=":material/info:",
    )


def india_congestion_legend() -> None:
    """Presentation bands for the real 0-100 Congestion Level in the India CSV."""
    st.table(
        {
            "Band": [label for _, _, label in india_service.CONGESTION_BANDS],
            "Congestion Level": [">= 85", "70-84", "55-69", "< 55"],
        },
        border="horizontal",
        width="content",
    )
    st.caption("Bands are presentation cutoffs for the real CSV index, not an official classification.")
