"""India database & system — separate tables, separate model, real rows."""

from __future__ import annotations

import streamlit as st

from frontend import components, data_access

st.title("India database & system")
st.caption(
    "Real PostgreSQL rows for the India daily dataset and its separate "
    "next-day forecasts · never written to the METR-LA tables"
)

counts = data_access.india_db_counts()
report = data_access.india_import_report()
model = data_access.india_model_summary()

components.dashboard_header(
    "India storage overview",
    f"{report['connected_to']} · {report['database']}",
    [
        {"label": "India observations", "value": f"{counts['observations']:,}"},
        {"label": "India predictions", "value": f"{counts['predictions']:,}"},
        {"label": "Areas", "value": str(report["n_areas"])},
        {"label": "Daily rows in source", "value": f"{report['raw_rows']:,}"},
        {"label": "Model parameters", "value": f"{model['parameter_count']:,}"},
    ],
)

st.info(
    "Two dedicated tables hold India data: `india_daily_observations` "
    "(real CSV area-day aggregates) and `india_next_day_predictions` "
    "(saved forecasts). The METR-LA `traffic_observations` and "
    "`traffic_predictions` tables are untouched by this pipeline.",
    icon=":material/storage:",
)

with st.container(border=True):
    components.section("Storage schema")
    st.table(
        {
            "Table": ["india_daily_observations", "india_next_day_predictions"],
            "Purpose": [
                "Real area/day aggregates from the verified Kaggle CSV",
                "Next-day mean-speed forecasts from the separate India MLP",
            ],
            "Uniqueness": [
                "one row per (area, date)",
                "one row per (area, target_date, model_name)",
            ],
            "Rows now": [f"{counts['observations']:,}", f"{counts['predictions']:,}"],
        },
        border="horizontal",
        width="stretch",
    )

with st.container(border=True):
    components.section("Import report", "Measured when the real CSV was copied into PostgreSQL")
    st.json(report)

with st.container(border=True):
    components.section("Saved next-day forecasts", "Read back from the India prediction table")
    predictions = data_access.india_stored_predictions(100)
    if predictions.empty:
        st.info(
            "No forecast has been saved yet. Use the Save button on "
            "[**India forecast**](/india_forecast).",
            icon=":material/info:",
        )
    else:
        st.dataframe(
            predictions,
            hide_index=True,
            width="stretch",
            alt="Saved India next-day predictions from PostgreSQL",
        )

with st.container(border=True):
    components.section("Recent real observations", "Read back from the India observation table")
    st.dataframe(
        data_access.india_recent_observations(200),
        hide_index=True,
        width="stretch",
        height=340,
        alt="Recent India area-day observations from PostgreSQL",
    )

with st.expander("India model artifact details"):
    st.json(model)
    st.caption(
        "Checkpoint: models/trained/india_forecaster.pth · config: "
        "models/trained/india_model_config.json · metrics: "
        "results/india_evaluation/metrics.json"
    )
