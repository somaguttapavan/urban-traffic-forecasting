"""India NEXT-DAY forecast — a separate real model, never a +30/+60 claim."""

from __future__ import annotations

import streamlit as st

from backend import india_forecast_service
from frontend import components, data_access

components.india_next_day_banner()
st.title("India next-day forecast (separate model)")
st.caption(
    "Trained on the real daily Bangalore CSV · one mean-speed prediction per area "
    "for the next recorded day · measured on a held-out chronological test set"
)

summary = data_access.india_forecast_summary()
table = data_access.india_forecast_table()
model = data_access.india_model_summary()

components.dashboard_header(
    "Next recorded day · " + summary["target_date"],
    f"{summary['model_name']} · {summary['horizon']} · history through {summary['history_through']}",
    [
        {"label": "Areas forecast", "value": str(summary["areas"])},
        {"label": "Mean predicted speed", "value": f"{summary['mean_predicted_speed']:.2f}"},
        {"label": "Min / max", "value": f"{summary['min_predicted_speed']:.1f} / {summary['max_predicted_speed']:.1f}"},
        {"label": "Dominant band", "value": summary["dominant_band"]},
        {"label": "Model parameters", "value": f"{model['parameter_count']:,}"},
    ],
)

with st.container(border=True):
    components.section(
        "Predicted mean speed by area",
        "Target date " + summary["target_date"] + " · speed scale as supplied in the CSV",
    )
    st.dataframe(
        table[
            [
                "area", "predicted_speed", "predicted_congestion_index",
                "congestion_band", "recent_mean_congestion", "lag1", "last_observed_date",
            ]
        ].rename(
            columns={
                "area": "Area",
                "predicted_speed": "Predicted next-day speed",
                "predicted_congestion_index": "Estimated congestion index",
                "congestion_band": "Band",
                "recent_mean_congestion": "Recent real congestion (14d)",
                "lag1": "Last real speed",
                "last_observed_date": "History through",
            }
        ).round(
            {
                "Predicted next-day speed": 2,
                "Estimated congestion index": 1,
                "Recent real congestion (14d)": 1,
                "Last real speed": 2,
            }
        ),
        hide_index=True,
        width="stretch",
        alt="Real India next-day mean-speed predictions for all eight areas",
    )
    st.caption(
        "The congestion index is estimated from the real CSV's own "
        "speed/congestion relationship (training dates only, weak correlation). "
        "The last column is the measured mean congestion over each area's real "
        "last 14 days, shown for comparison — it is not a congestion forecast."
    )
    components.india_congestion_legend()

areas = table["area"].tolist()
with st.container(border=True):
    components.section("One area in detail", "Real recent history and the next-day prediction")
    selected = st.selectbox("Area", options=areas, key="india_forecast_area")
    detail = data_access.india_forecast_area_detail(selected)
    prediction = detail["prediction"]
    col_left, col_right = st.columns([1, 1.6], gap="medium")
    with col_left:
        st.metric("Predicted next-day speed", f"{prediction['predicted_speed']:.2f}")
        st.metric("Last real speed", f"{prediction['lag1']:.2f}")
        st.metric("Congestion band", prediction["congestion_band"])
        st.caption(f"Target: {prediction['target_date']} · history: {prediction['history_days']} real days")
    with col_right:
        st.dataframe(
            detail["history"],
            hide_index=True,
            width="stretch",
            alt=f"Last 14 real daily speeds for {selected}",
        )
        st.line_chart(
            detail["history"].set_index("date")[["mean_speed"]],
            alt=f"Real recent daily mean speed in {selected}",
            height=220,
        )

with st.container(border=True):
    components.section("Save this forecast", "Stored only in the separate India table")
    st.caption(
        "Saving writes one row per area to `india_next_day_predictions`. It never "
        "writes to the METR-LA observation or prediction tables."
    )
    if st.button("Save next-day forecast", type="primary", icon=":material/save:"):
        saved = india_forecast_service.persist_forecast(
            india_forecast_service.next_day_forecast()
        )
        st.success(f"Saved {saved['inserted']} rows (already stored: {saved['skipped']}).")
        data_access.india_db_counts.clear()
        data_access.india_stored_predictions.clear()

st.caption(
    "See [**India model performance**](/india_model_performance) for measured "
    "test metrics and the baseline comparison."
)
