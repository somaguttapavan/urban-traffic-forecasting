"""Supplementary India data: real bytes, honest labels, no forecast contamination."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from backend import india_service
from backend.config import PROJECT_ROOT

INDIA_DIR = PROJECT_ROOT / "data" / "raw" / "india"


def test_real_csv_is_present_and_hash_matches_manifest():
    manifest = india_service.source_manifest()
    csv = INDIA_DIR / "Banglore_traffic_Dataset.csv"
    assert csv.is_file()
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    assert digest == manifest["files"][0]["sha256"]
    assert manifest["files"][0]["size_bytes"] == csv.stat().st_size
    assert manifest["role_in_project"].startswith("SUPPLEMENTARY")


def test_daily_summary_reports_measured_facts_only():
    s = india_service.daily_summary()
    assert s["rows"] == 8936
    assert s["columns"] == 16
    assert s["n_days"] == 952
    assert s["n_areas"] == 8
    assert s["n_roads"] == 16
    assert s["first_date"] == "2022-01-01"
    assert s["last_date"] == "2024-08-09"
    assert s["resolution"].startswith("daily")
    assert s["forecast_eligible"] is False


def test_area_and_road_summaries_are_real_aggregates():
    areas = india_service.area_summary()
    roads = india_service.road_summary(15)
    assert len(areas) == 8
    assert len(roads) == 15
    assert set(["Area Name", "mean_speed_mph", "observations"]).issubset(areas.columns)
    assert areas["observations"].sum() == 8936
    assert roads["observations"].sum() <= 8936


def test_daily_trend_and_area_filter():
    trend = india_service.daily_trend()
    assert len(trend) == 952
    assert isinstance(trend["Date"].iloc[0], pd.Timestamp)
    one_area = india_service.daily_trend("Indiranagar")
    # Not every area is reported on every day in the real dataset.
    assert 0 < len(one_area) <= 952
    assert one_area["mean_speed_mph"].notna().all()


def test_forecast_modules_do_not_import_india_service():
    """Guarantee the supplementary data never reaches the forecasting pipeline."""
    for name in ("prediction_service.py", "traffic_service.py", "congestion_service.py"):
        source = (PROJECT_ROOT / "backend" / name).read_text(encoding="utf-8")
        assert "india_service" not in source
    for name in ("train_lstm.py", "evaluate_model.py"):
        path = PROJECT_ROOT / "training" / name
        if path.exists():
            assert "india_service" not in path.read_text(encoding="utf-8")


def test_ninth_page_wired_into_navigation():
    app = (PROJECT_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert "app_pages/9_india_daily.py" in app
    assert (PROJECT_ROOT / "app_pages" / "9_india_daily.py").is_file()


def test_india_is_the_first_page_in_navigation():
    """India is first preference: its page is the landing page in the sidebar."""
    app = (PROJECT_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert app.index("app_pages/9_india_daily.py") < app.index("app_pages/1_overview.py")
    assert "India (first preference)" in app


def test_india_coordinates_are_real_osm_values_with_provenance():
    source = india_service.coordinate_source()
    assert "OpenStreetMap" in source["source"]
    assert "ODbL" in source["licence"]
    assert source["areas"]
    csv_areas = set(india_service.area_names())
    assert {a["area"] for a in source["areas"]} == csv_areas
    for area in source["areas"]:
        assert 12.7 < area["latitude"] < 13.2      # Bangalore latitude band
        assert 77.4 < area["longitude"] < 77.9     # Bangalore longitude band
        assert area["osm_id"] is not None          # every point is a real OSM object
        assert "Karnataka" in area["display_name"] and "India" in area["display_name"]


def test_mapped_areas_join_is_real_and_complete():
    frame = india_service.mapped_areas()
    assert len(frame) == 8
    assert set(frame["area"]) == set(india_service.area_names())
    assert frame["latitude"].between(12.7, 13.2).all()
    assert frame["longitude"].between(77.4, 77.9).all()
    assert frame["observations"].sum() == 8936
    # Colours/bands come from the real congestion bands, never invented.
    valid_colors = {color for _, color, _ in india_service.CONGESTION_BANDS}
    assert set(frame["color"]).issubset(valid_colors)
    assert frame["band"].notna().all()


def test_india_map_is_wired_into_the_network_views():
    components = (PROJECT_ROOT / "frontend" / "components.py").read_text(encoding="utf-8")
    assert "def india_network_map_panel" in components
    assert "st.map(" in components
    india_page = (PROJECT_ROOT / "app_pages" / "9_india_daily.py").read_text(encoding="utf-8")
    assert "india_network_map_panel()" in india_page
    network_page = (PROJECT_ROOT / "app_pages" / "2_network.py").read_text(encoding="utf-8")
    assert "India (Bangalore)" in network_page
    assert "india_network_map_panel()" in network_page
