"""Preferred India traffic source slot — real user-provided data only.

This project PREFERS a real India traffic dataset for the forecasting task.
The real Bangalore CSV that ships in ``data/raw/india/`` is SUPPLEMENTARY only
(daily resolution — see INDIA_DATASETS_EVALUATION.md) and cannot be activated
as the forecasting source. To activate a real *sub-hourly* India source, provide
a REAL dataset (downloaded from Kaggle, Hugging Face, an official portal, etc.)
in a local directory and describe it with ``data_collection/india_source.json``
(copy ``india_source.example.json`` as a template). Nothing is fabricated here.

Until that configuration exists, :func:`load_india_source` raises
:class:`IndiaSourceUnavailable`, the downloader reports the skip explicitly, and
the already-verified METR-LA source is used. Nothing about the current build,
metrics, model, database, dashboard or export changes as a result of this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

CONFIG_PATH = Path(
    os.getenv(
        "INDIA_SOURCE_CONFIG",
        str(Path(__file__).resolve().with_name("india_source.json")),
    )
)

# Datasets the user supplied on 2026-11-17 that were evaluated and REJECTED for
# this +30/+60-minute speed-forecasting task. Full evidence is in
# INDIA_DATASETS_EVALUATION.md. They are blocked here so they cannot be
# accidentally activated later. This is a factual record, not fabricated data.
REJECTED_INDIA_SOURCES: dict[str, str] = {
    "manjotpahwa/indian-driving-dataset": (
        "9.04 GB of dashboard-camera segmentation images (IDD20k); no speed time "
        "series, no sensor IDs, no timestamped speeds."
    ),
    "preethamgouda/banglore-city-traffic-dataset": (
        "Daily-only resolution (one row per road per day, no time-of-day); cannot "
        "support a real 30/60-minute forecast. Values also appear estimated."
    ),
}


def assert_not_rejected(config: dict[str, Any]) -> None:
    """Refuse to activate a dataset previously evaluated and rejected."""
    haystack = " ".join(
        str(config.get(key, "")) for key in ("source_url", "dataset_name", "label", "notes")
    ).lower()
    for handle, reason in REJECTED_INDIA_SOURCES.items():
        if handle.lower() in haystack:
            raise IndiaSourceUnavailable(
                f"Rejected India dataset configured ({handle}): {reason} "
                "See INDIA_DATASETS_EVALUATION.md. Using METR-LA fallback."
            )


class IndiaSourceUnavailable(RuntimeError):
    """Raised when no real, configured India dataset is available yet."""


@dataclass(frozen=True)
class IndiaFileSpec:
    """One real source file and where to stage it under data/raw/."""

    source_file: str
    local_path: str
    file_format: str = "csv"

    @property
    def triple(self) -> tuple[str, str, str]:
        return (self.source_file, self.local_path, self.file_format)


@dataclass(frozen=True)
class IndiaSource:
    """A real, user-provided India traffic dataset ready for verification."""

    label: str
    dataset_name: str
    source_url: str
    license: str
    notes: str
    local_dir: Path
    files: tuple[IndiaFileSpec, ...]
    repo_id: str = "user-provided/india-traffic"

    @property
    def url(self) -> str:
        return self.source_url or "user-provided (see india_source.json)"

    @property
    def manifest_meta(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "notes": self.notes,
            "source_url": self.source_url,
            "license": self.license,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_india_source() -> IndiaSource:
    """Load the real India source configuration, or explain why it is unavailable.

    The configuration file must exist, be ``enabled: true``, and point at a
    local directory containing actual files. This function never creates data.
    """
    if not CONFIG_PATH.exists():
        raise IndiaSourceUnavailable(
            f"No India dataset configured yet ({CONFIG_PATH.name} is absent). "
            "Copy india_source.example.json to india_source.json, point it at a "
            "REAL downloaded dataset, then re-run. Using METR-LA fallback."
        )

    # utf-8-sig tolerates a BOM, which editors and PowerShell commonly add.
    config: dict[str, Any] = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    if not config.get("enabled", False):
        raise IndiaSourceUnavailable(
            "India source is present but disabled (enabled=false). Using METR-LA fallback."
        )
    assert_not_rejected(config)

    raw_local_dir = config.get("local_dir")
    if not raw_local_dir:
        raise IndiaSourceUnavailable("India source has no local_dir configured.")
    local_dir = Path(raw_local_dir)
    if not local_dir.is_absolute():
        local_dir = PROJECT_ROOT / local_dir
    if not local_dir.is_dir():
        raise IndiaSourceUnavailable(f"India dataset directory does not exist: {local_dir}")

    files_cfg = config.get("files")
    if not isinstance(files_cfg, list) or not files_cfg:
        raise IndiaSourceUnavailable("India source must list at least one real file.")

    files: list[IndiaFileSpec] = []
    missing: list[str] = []
    for entry in files_cfg:
        spec = IndiaFileSpec(
            source_file=str(entry["source_file"]),
            local_path=str(entry["local_path"]),
            file_format=str(entry.get("format", "csv")),
        )
        if not (local_dir / spec.source_file).is_file():
            missing.append(spec.source_file)
        files.append(spec)
    if missing:
        raise IndiaSourceUnavailable(
            "Configured India source files are missing: " + ", ".join(missing)
        )

    # Refuse to overwrite the verified METR-LA files in data/raw/.
    for spec in files:
        if not spec.local_path.startswith("india/"):
            raise IndiaSourceUnavailable(
                f"India files must stage under data/raw/india/, got {spec.local_path!r}"
            )

    return IndiaSource(
        label=str(config.get("label", "India traffic (user-provided real dataset)")),
        dataset_name=str(config.get("dataset_name", "IndiaTraffic")),
        source_url=str(config.get("source_url", "")),
        license=str(config.get("license", "")),
        notes=str(config.get("notes", "Real India traffic data supplied by the user.")),
        local_dir=local_dir,
        files=tuple(files),
    )


def stage_india_file(source: IndiaSource, spec: IndiaFileSpec, raw_dir: Path) -> dict[str, Any]:
    """Copy one real local file into data/raw/ and record its size and SHA-256."""
    origin = source.local_dir / spec.source_file
    destination = raw_dir / spec.local_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and sha256_file(destination) == sha256_file(origin):
        status = "skipped_verified"
    else:
        shutil.copy2(origin, destination)
        status = "staged"

    digest = sha256_file(destination)
    _log(f"  {status.upper():<16} {destination.relative_to(raw_dir)} (sha256={digest[:12]}…)")
    return {
        "remote_path": spec.source_file,
        "local_path": str(destination.relative_to(raw_dir)).replace("\\", "/"),
        "size_bytes": destination.stat().st_size,
        "sha256": digest,
        "status": status,
        "format": spec.file_format,
        "source_file": str(origin),
    }


def _log(message: str) -> None:
    print(message, flush=True)
