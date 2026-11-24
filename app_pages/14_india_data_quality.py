"""India data quality — measured facts, gaps and honest limitations."""

from __future__ import annotations

import streamlit as st

from frontend import components, data_access

st.title("India data quality")
st.caption(
    "Every number on this page is measured directly from the verified daily "
    "Bangalore CSV, its manifest, or the next-day model's recorded split."
)

quality = data_access.india_daily_data_quality()
manifest = data_access.india_source_manifest()
metrics = data_access.india_performance_view()["metrics"]

components.dashboard_header(
    "Source verification",
    f"{manifest['kaggle_handle']} · {manifest['license']}",
    [
        {"label": "Real CSV rows", "value": f"{quality['rows']:,}"},
        {"label": "Columns", "value": str(quality["columns"])},
        {"label": "Area-day rows", "value": f"{quality['area_day_rows']:,}"},
        {"label": "Reported days", "value": f"{quality['n_days']:,}"},
        {"label": "Null cells", "value": str(quality["null_cells"])},
    ],
)

with st.container(border=True):
    components.section("Measured dataset facts")
    st.table(
        {
            "Fact": [
                "Date range", "Resolution", "Areas", "Duplicate whole rows",
                "Duplicate (area, date) rows", "Possible area-days", "Observed area-days",
                "Mean area-day speed", "Speed range",
            ],
            "Measured value": [
                f"{quality['first_date']} to {quality['last_date']}",
                quality["resolution"],
                "8",
                f"{quality['duplicate_rows']:,}",
                f"{quality['duplicate_area_days']:,}",
                f"{quality['possible_area_days']:,}",
                f"{quality['area_day_rows']:,}",
                f"{quality['speed_mean']:.3f}",
                f"{quality['speed_min']:.2f} to {quality['speed_max']:.2f}",
            ],
        },
        border="horizontal",
        width="stretch",
    )
    st.caption(
        "Several roads report the same area on the same day. Those are genuine "
        "separate records, not duplicates to delete; they are averaged into one "
        "real area-day value for the next-day model."
    )

with st.container(border=True):
    components.section("Temporal structure (the honest limitation)")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Global lag-1 correlation", f"{quality['global_lag1_correlation']:.4f}")
    col_b.metric("Global lag-7 correlation", f"{quality['global_lag7_correlation']:.4f}")
    col_c.metric("Speed / congestion correlation", f"{quality['speed_congestion_correlation']:.4f}")
    st.warning(
        "The real daily series has almost no day-to-day autocorrelation. A "
        "next-day speed forecast is therefore intrinsically hard on this data: "
        "a historical-mean baseline is competitive. This is a property of the "
        "source data, not a hidden implementation defect.",
        icon=":material/info:",
    )

with st.container(border=True):
    components.section("Chronological model split", metrics["split"])
    st.dataframe(
        [
            {"Partition": name.upper(), "First target date": dates[0], "Last target date": dates[1]}
            for name, dates in metrics["splits"].items()
        ],
        hide_index=True,
        width="stretch",
        alt="Real chronological train/validation/test split dates",
    )
    st.caption(
        f"Total causal sequences: {metrics['n_samples']:,} · "
        f"train {metrics['n_train']:,} · validation {metrics['n_validation']:,} · "
        f"test {metrics['n_test']:,}. Splits are by date, never random."
    )

with st.container(border=True):
    components.section("Geographic coverage and source")
    st.json(manifest)
    st.caption(
        "The CSV has no latitude/longitude. Map points come from the recorded "
        "OpenStreetMap geocoding results (ODbL), not from invented coordinates."
    )

st.caption(
    "See [**India database & system**](/india_database) for the separate tables "
    "and stored next-day forecasts."
)
