"""Data quality: provenance, splits, outage handling and EDA charts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backend.config import PROJECT_ROOT
from frontend import components, data_access

st.title("Los Angeles data quality")
st.caption("Audit trail for the real METR-LA data used to train and evaluate the model.")

view = data_access.data_quality_view()
report = data_access.dataset_report()

with st.container(border=True):
    st.subheader("Dataset provenance")
    st.table(
        {
            "Field": [
                "Dataset",
                "Source",
                "Sensors",
                "First timestamp",
                "Last timestamp",
                "Sampling interval",
            ],
            "Value": [
                view["dataset"],
                view["source"],
                str(view["sensors"]),
                view["timeline"]["first_timestamp"],
                view["timeline"]["last_timestamp"],
                f"{view['timeline']['sampling_interval_minutes']} min",
            ],
        },
        border="horizontal",
        width="content",
    )

with st.container(border=True):
    st.subheader("Chronological splits")
    splits = pd.DataFrame(
        [
            {
                "Split": name,
                "Start index": bounds[0],
                "End index": bounds[1],
                "Steps": bounds[1] - bounds[0],
                "Share": f"{100 * (bounds[1] - bounds[0]) / view['timeline']['steps']:.0f}%",
            }
            for name, bounds in view["split_ranges"].items()
        ]
    )
    st.dataframe(splits, hide_index=True, alt="Chronological train, validation and test ranges")
    st.caption("Splits are contiguous in time; no random shuffling across the timeline.")

with st.container(border=True):
    st.subheader("Outage handling")
    imputation = view["imputation"]
    components.metric_cards(
        [
            {"label": "Outage cells masked", "value": f"{imputation['outage_cells_masked']:,}"},
            {"label": "Outage share", "value": f"{imputation['outage_percentage']:.2f}%"},
            {"label": "Filled from past", "value": f"{imputation['filled_from_past']:,}"},
            {"label": "Filled from median", "value": f"{imputation['filled_from_train_median']:,}"},
        ]
    )
    st.caption(imputation["imputation_policy"])
    st.info(
        "A raw speed of 0 mph in METR-LA is treated as an outage marker, not free-flow traffic.",
        icon=":material/info:",
    )

with st.container(border=True):
    st.subheader("Normalization")
    st.table(
        {
            "Property": ["Scaler", "Fitted on", "Mean (mph)", "Scale (mph)"],
            "Value": [
                view["scaler"]["type"],
                view["scaler"]["fitted_on"],
                str(view["scaler"]["speed_mean_mph"]),
                str(view["scaler"]["speed_scale_mph"]),
            ],
        },
        border="horizontal",
        width="content",
    )

with st.container(border=True):
    st.subheader("Sensor graph")
    graph = view["sensor_graph"]
    components.metric_cards(
        [
            {"label": "Location rows", "value": f"{graph['location_rows']}"},
            {"label": "Unique sensor IDs", "value": f"{graph['unique_physical_sensor_ids']}"},
            {"label": "Latitude range", "value": f"{graph['latitude_min']:.2f}–{graph['latitude_max']:.2f}"},
            {"label": "Longitude range", "value": f"{graph['longitude_min']:.2f}–{graph['longitude_max']:.2f}"},
        ]
    )

with st.container(border=True):
    st.subheader("Exploratory data analysis")
    eda_dir = PROJECT_ROOT / "results" / "eda"
    charts = sorted(eda_dir.glob("*.html"))
    st.caption(f"{len(charts)} charts generated from the real dataset during preprocessing.")
    for path in charts:
        with st.expander(path.stem.replace("_", " ").title(), expanded=False):
            st.iframe(path, height=520, alt=f"EDA chart: {path.stem.replace('_', ' ')}")

st.caption(
    "The downloaded parquet files are verified by SHA-256 in results/../data/raw/dataset_manifest.json. "
    "See DATASET_REPORT.md for the full provenance record."
)
