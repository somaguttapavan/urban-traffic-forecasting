"""India is the preferred source in code; no India data is fabricated or bundled."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import data_collection.india_source as india
from data_collection.download_dataset import (
    PRIMARY,
    SOURCE_PREFERENCE,
    build_candidates,
)
from data_collection.india_source import (
    IndiaSource,
    IndiaSourceUnavailable,
    assert_not_rejected,
    load_india_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_india_is_first_in_source_preference():
    assert SOURCE_PREFERENCE[0] == "india"
    assert "primary" in SOURCE_PREFERENCE and "alternative" in SOURCE_PREFERENCE
    assert build_candidates("auto")[0] == "india"
    assert build_candidates("auto") == ["india", "primary", "alternative"]
    assert build_candidates("india") == ["india"]


def test_unconfigured_india_source_skips_with_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(india, "CONFIG_PATH", tmp_path / "missing_india.json")
    with pytest.raises(IndiaSourceUnavailable, match="No India dataset configured"):
        load_india_source()


def test_disabled_india_source_is_not_used(monkeypatch, tmp_path):
    config = tmp_path / "india_source.json"
    config.write_text(json.dumps({"enabled": False}), encoding="utf-8")
    monkeypatch.setattr(india, "CONFIG_PATH", config)
    with pytest.raises(IndiaSourceUnavailable, match="disabled"):
        load_india_source()


def test_india_source_rejects_missing_real_files(monkeypatch, tmp_path):
    config = tmp_path / "india_source.json"
    config.write_text(
        json.dumps(
            {
                "enabled": True,
                "local_dir": str(tmp_path / "india_raw"),
                "files": [{"source_file": "train.csv", "local_path": "india/train.csv"}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "india_raw").mkdir()
    monkeypatch.setattr(india, "CONFIG_PATH", config)
    with pytest.raises(IndiaSourceUnavailable, match="missing"):
        load_india_source()


def test_india_files_must_stage_under_india_subdirectory(monkeypatch, tmp_path):
    raw = tmp_path / "india_raw"
    raw.mkdir()
    (raw / "train.csv").write_text("timestamp,sensor_id,speed_mph\n", encoding="utf-8")
    config = tmp_path / "india_source.json"
    config.write_text(
        json.dumps(
            {
                "enabled": True,
                "local_dir": str(raw),
                "files": [{"source_file": "train.csv", "local_path": "train.csv"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(india, "CONFIG_PATH", config)
    with pytest.raises(IndiaSourceUnavailable, match="data/raw/india/"):
        load_india_source()


def test_real_configured_file_is_staged_with_hash(tmp_path):
    source_dir = tmp_path / "real_india_data"
    source_dir.mkdir()
    original = source_dir / "train.csv"
    payload = b"timestamp,sensor_id,speed_mph\n2012-03-01 00:00:00,1,42.5\n"
    original.write_bytes(payload)

    source = IndiaSource(
        label="real India test data",
        dataset_name="IndiaTrafficTest",
        source_url="https://example.org/real-dataset",
        license="Test",
        notes="test only",
        local_dir=source_dir,
        files=(india.IndiaFileSpec("train.csv", "india/train.csv", "csv"),),
    )
    raw = tmp_path / "raw"
    record = india.stage_india_file(source, source.files[0], raw)

    staged = raw / "india" / "train.csv"
    assert staged.read_bytes() == payload  # exact real bytes, nothing generated
    assert record["sha256"] == india.sha256_file(original)
    assert record["status"] == "staged"
    assert record["size_bytes"] == len(payload)
    assert record["format"] == "csv"


@pytest.mark.parametrize("handle", [
    "manjotpahwa/indian-driving-dataset",
    "preethamgouda/banglore-city-traffic-dataset",
])
def test_evaluated_india_datasets_are_blocked(handle):
    assert handle in india.REJECTED_INDIA_SOURCES
    with pytest.raises(IndiaSourceUnavailable, match="Rejected India dataset"):
        assert_not_rejected({"enabled": True, "source_url": f"https://www.kaggle.com/datasets/{handle}"})


def test_rejection_check_is_case_insensitive_and_scans_notes():
    with pytest.raises(IndiaSourceUnavailable, match="Rejected India dataset"):
        assert_not_rejected({"notes": "source: https://www.kaggle.com/datasets/MANJOTPAHWA/Indian-Driving-Dataset"})


def test_unrelated_source_is_not_blocked():
    assert_not_rejected({"source_url": "https://www.kaggle.com/datasets/some/other-real-dataset"})


def test_bom_prefixed_config_is_parsed_and_rejection_still_applies(monkeypatch, tmp_path):
    config = tmp_path / "india_source.json"
    payload = json.dumps({
        "enabled": True,
        "source_url": "https://www.kaggle.com/datasets/manjotpahwa/indian-driving-dataset",
    }).encode("utf-8")
    config.write_bytes(b"\xef\xbb\xbf" + payload)  # UTF-8 BOM, as PowerShell adds
    monkeypatch.setattr(india, "CONFIG_PATH", config)
    with pytest.raises(IndiaSourceUnavailable, match="Rejected India dataset"):
        load_india_source()


def test_current_manifest_still_records_metr_la_no_switch_happened():
    manifest = json.loads(
        (PROJECT_ROOT / "data" / "raw" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["dataset_name"] == "METR-LA"
    assert manifest["source"]["repo_id"] == PRIMARY.repo_id
    assert (PROJECT_ROOT / "data_collection" / "india_source.json").exists() is False
