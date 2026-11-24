"""Urban Traffic Flow & Congestion Forecasting System — Streamlit dashboard.

Run with:
    streamlit run streamlit_app.py --server.port 8501

India is the first preference: its overview and full feature set (next-day
forecast, observations, congestion, model performance, data quality and
separate database) come first. The Los Angeles pages use real METR-LA data and
the trained LSTM for honest +30/+60-minute speed forecasts. No page fabricates
observations, coordinates or metrics.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Urban traffic forecasting",
    page_icon=":material/traffic:",
    layout="wide",
    initial_sidebar_state="expanded",
)

page = st.navigation(
    {
        "India (first preference)": [
            st.Page(
                "app_pages/9_india_daily.py",
                title="India overview",
                icon=":material/public:",
            ),
            st.Page(
                "app_pages/10_india_forecast.py",
                title="India next-day forecast",
                icon=":material/query_stats:",
            ),
            st.Page(
                "app_pages/11_india_observations.py",
                title="India observations",
                icon=":material/history:",
            ),
            st.Page(
                "app_pages/12_india_congestion.py",
                title="India congestion analysis",
                icon=":material/analytics:",
            ),
            st.Page(
                "app_pages/13_india_model_performance.py",
                title="India model performance",
                icon=":material/bar_chart:",
            ),
            st.Page(
                "app_pages/14_india_data_quality.py",
                title="India data quality",
                icon=":material/verified:",
            ),
            st.Page(
                "app_pages/15_india_database.py",
                title="India database & system",
                icon=":material/storage:",
            ),
        ],
        "Los Angeles traffic forecasting": [
            st.Page(
                "app_pages/1_overview.py",
                title="LA overview",
                icon=":material/home:",
            ),
            st.Page(
                "app_pages/4_forecast.py",
                title="LA speed forecast (+30 / +60)",
                icon=":material/query_stats:",
            ),
            st.Page(
                "app_pages/2_network.py",
                title="LA sensor network map",
                icon=":material/traffic:",
            ),
            st.Page(
                "app_pages/3_observations.py",
                title="LA historical observations",
                icon=":material/history:",
            ),
            st.Page(
                "app_pages/5_congestion.py",
                title="LA congestion analysis",
                icon=":material/analytics:",
            ),
        ],
        "Model & data (METR-LA)": [
            st.Page(
                "app_pages/6_model_performance.py",
                title="LA model performance",
                icon=":material/bar_chart:",
            ),
            st.Page(
                "app_pages/7_data_quality.py",
                title="LA data quality",
                icon=":material/verified:",
            ),
            st.Page(
                "app_pages/8_database.py",
                title="LA database & system",
                icon=":material/storage:",
            ),
        ],
    },
    position="sidebar",
    expanded=True,
)
page.run()
