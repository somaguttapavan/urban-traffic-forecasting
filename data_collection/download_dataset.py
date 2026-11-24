"""Download and verify real traffic data, preferring a real India dataset.

Run from the project root:

    python -m data_collection.download_dataset

Source preference (``--source auto``, the default):

    1. **India** — a REAL user-provided dataset configured via
       ``data_collection/india_source.json`` (see the ``.example`` template).
    2. **METR-LA primary** — ``witgaw/METR-LA`` (currently used and verified).
    3. **METR-LA alternative** — ``THULab/METR-LA``.

India is the first preference but is skipped with an explicit message until a
real dataset is supplied; no India data is invented or downloaded by default.
The source that was actually used is written to
``data/raw/dataset_manifest.json`` so a switch is never silent.

The script is idempotent: files whose size (and previously recorded SHA-256)
match the remote metadata are skipped. Raw files are never modified in place;
downloads go to ``*.part`` and are atomically renamed after verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from data_collection.india_source import (
    IndiaSource,
    IndiaSourceUnavailable,
    load_india_source,
    stage_india_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "dataset_manifest.json"

HF_API = "https://huggingface.co/api/datasets"
HF_RESOLVE = "https://huggingface.co/datasets"

CHUNK_SIZE = 1024 * 1024
REQUEST_TIMEOUT = 60
MAX_RETRIES = 4


@dataclass(frozen=True)
class DatasetSource:
    repo_id: str
    label: str
    # (remote repository path, local path relative to data/raw, format tag)
    files: tuple[tuple[str, str, str], ...]
    local_subdir: str = ""


PRIMARY = DatasetSource(
    repo_id="witgaw/METR-LA",
    label="primary (Hugging Face parquet conversion of METR-LA)",
    files=(
        ("train.parquet", "train.parquet", "parquet"),
        ("val.parquet", "val.parquet", "parquet"),
        ("test.parquet", "test.parquet", "parquet"),
        ("sensor_graph/adj_mx.npy", "sensor_graph/adj_mx.npy", "npy"),
        ("sensor_graph/adj_mx_mapping.json", "sensor_graph/adj_mx_mapping.json", "json"),
        ("sensor_graph/distances.csv", "sensor_graph/distances.csv", "csv"),
        ("sensor_graph/sensor_locations.csv", "sensor_graph/sensor_locations.csv", "csv"),
        ("README.md", "source_README.md", "markdown"),
    ),
)

ALTERNATIVE = DatasetSource(
    repo_id="THULab/METR-LA",
    label="alternative (THULab TsFile conversion of METR-LA)",
    files=(
        ("metr_la_train.tsfile", "thulab/metr_la_train.tsfile", "tsfile"),
        ("metr_la_val.tsfile", "thulab/metr_la_val.tsfile", "tsfile"),
        ("metr_la_test.tsfile", "thulab/metr_la_test.tsfile", "tsfile"),
        ("sensor_graph/adj_mx.npy", "thulab/sensor_graph/adj_mx.npy", "npy"),
        ("sensor_graph/adj_mx_mapping.json", "thulab/sensor_graph/adj_mx_mapping.json", "json"),
        ("sensor_graph/distances.csv", "thulab/sensor_graph/distances.csv", "csv"),
        ("sensor_graph/sensor_locations.csv", "thulab/sensor_graph/sensor_locations.csv", "csv"),
        ("README.md", "thulab/source_README.md", "markdown"),
    ),
    local_subdir="thulab",
)

# India first, then the two documented METR-LA repositories. Kept as an ordered
# tuple so tests and operators can see the preference without downloading.
SOURCE_PREFERENCE = ("india", "primary", "alternative")


def build_candidates(selection: str) -> list[str]:
    """Return the ordered source keys for a CLI selection."""
    if selection == "auto":
        return list(SOURCE_PREFERENCE)
    if selection in SOURCE_PREFERENCE:
        return [selection]
    raise ValueError(f"Unknown source selection: {selection}")


@dataclass
class DownloadResult:
    source: DatasetSource
    remote_info: dict[str, Any]
    files: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _log(message: str) -> None:
    print(message, flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remote_metadata(repo_id: str) -> tuple[str, dict[str, int]]:
    """Return (commit sha, {repo path: size}) from the Hugging Face API."""
    info_response = requests.get(f"{HF_API}/{repo_id}", timeout=REQUEST_TIMEOUT)
    info_response.raise_for_status()
    info = info_response.json()

    tree_response = requests.get(
        f"{HF_API}/{repo_id}/tree/main",
        params={"recursive": "true"},
        timeout=REQUEST_TIMEOUT,
    )
    tree_response.raise_for_status()
    sizes = {
        item["path"]: int(item["size"])
        for item in tree_response.json()
        if item.get("type") == "file"
    }
    return str(info["sha"]), sizes


def _download_one(
    repo_id: str,
    repo_path: str,
    destination: Path,
    expected_size: int | None,
    expected_sha256: str | None,
    force: bool,
) -> dict[str, Any]:
    """Download one file with retries, size/hash checks and atomic rename."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        actual_size = destination.stat().st_size
        size_ok = expected_size is None or actual_size == expected_size
        hash_ok = True
        if expected_sha256:
            hash_ok = _sha256(destination) == expected_sha256
        if size_ok and hash_ok:
            _log(f"  SKIP  {destination.relative_to(RAW_DIR)} (already verified)")
            return {
                "remote_path": repo_path,
                "local_path": str(destination.relative_to(RAW_DIR)).replace("\\", "/"),
                "size_bytes": actual_size,
                "sha256": expected_sha256 or _sha256(destination),
                "status": "skipped_verified",
            }
        _log(f"  RE-DOWNLOAD {destination.relative_to(RAW_DIR)} (local file failed verification)")

    url = f"{HF_RESOLVE}/{repo_id}/resolve/main/{repo_path}?download=true"
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        temp_path = destination.with_suffix(destination.suffix + ".part")
        try:
            _log(f"  GET   {repo_path} (attempt {attempt}/{MAX_RETRIES})")
            with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT) as response:
                response.raise_for_status()
                written = 0
                started = time.time()
                with temp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            handle.write(chunk)
                            written += len(chunk)
                            if written % (25 * CHUNK_SIZE) < CHUNK_SIZE:
                                elapsed = max(time.time() - started, 1e-6)
                                _log(
                                    f"        {written / 1e6:.1f} MB "
                                    f"({written / elapsed / 1e6:.1f} MB/s)"
                                )

            if expected_size is not None and written != expected_size:
                raise ValueError(
                    f"size mismatch for {repo_path}: got {written}, expected {expected_size}"
                )

            digest = _sha256(temp_path)
            if expected_sha256 and digest != expected_sha256:
                raise ValueError(f"sha256 mismatch for {repo_path}")
            temp_path.replace(destination)

            _log(
                f"  OK    {destination.relative_to(RAW_DIR)} "
                f"({written / 1e6:.1f} MB, sha256={digest[:12]}…)"
            )
            return {
                "remote_path": repo_path,
                "local_path": str(destination.relative_to(RAW_DIR)).replace("\\", "/"),
                "size_bytes": written,
                "sha256": digest,
                "status": "downloaded",
            }
        except Exception as exc:  # network errors, size/hash mismatches
            last_error = exc
            _log(f"  WARN  failed: {exc}")
            temp_path.unlink(missing_ok=True)
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Could not download {repo_path} after {MAX_RETRIES} attempts: {last_error}")


def _verify_parquet_files(raw_dir: Path) -> dict[str, Any]:
    """Read parquet metadata only (no full load) to verify downloaded files."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - pyarrow is a stated dependency
        raise RuntimeError("pyarrow is required to verify parquet files") from exc

    report: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        path = raw_dir / f"{split}.parquet"
        parquet = pq.ParquetFile(path)
        columns = list(parquet.schema_arrow.names)
        report[split] = {
            "rows": int(parquet.metadata.num_rows),
            "row_groups": int(parquet.metadata.num_row_groups),
            "columns": len(columns),
            "first_columns": columns[:6],
            "last_columns": columns[-6:],
        }
    return report


def _read_source(source: DatasetSource, force: bool, previous: dict[str, Any]) -> DownloadResult:
    _log(f"\n=== Source: {source.repo_id} ({source.label}) ===")
    commit_sha, remote_sizes = _remote_metadata(source.repo_id)
    result = DownloadResult(
        source=source,
        remote_info={"repo_id": source.repo_id, "commit_sha": commit_sha, "remote_sizes": remote_sizes},
    )

    previous_files = {
        entry["remote_path"]: entry
        for entry in previous.get("files", [])
        if previous.get("source", {}).get("repo_id") == source.repo_id
    }

    for repo_path, local_rel, file_format in source.files:
        if repo_path not in remote_sizes:
            raise FileNotFoundError(f"{repo_path} is not present in {source.repo_id}")
        destination = RAW_DIR / local_rel
        prior = previous_files.get(repo_path, {})
        record = _download_one(
            repo_id=source.repo_id,
            repo_path=repo_path,
            destination=destination,
            expected_size=remote_sizes[repo_path],
            expected_sha256=prior.get("sha256") if destination.exists() else None,
            force=force,
        )
        record["format"] = file_format
        result.files.append(record)

    if source == PRIMARY:
        result.remote_info["parquet_verification"] = _verify_parquet_files(RAW_DIR)
    return result


def _read_india_source(source: IndiaSource) -> DownloadResult:
    """Verify and stage an already-downloaded real India dataset."""
    _log(f"\n=== Source: {source.label} ({source.dataset_name}) ===")
    result = DownloadResult(
        source=source,  # type: ignore[arg-type]  # both sources expose repo_id/label
        remote_info={
            "repo_id": source.repo_id,
            "commit_sha": "user-provided",
            "source_url": source.source_url,
        },
    )
    for spec in source.files:
        result.files.append(stage_india_file(source, spec, RAW_DIR))
    result.remote_info["all_sha256_recorded"] = all(f.get("sha256") for f in result.files)
    return result


def _write_manifest(result: DownloadResult) -> None:
    meta = getattr(result.source, "manifest_meta", {})
    manifest = {
        "dataset_name": meta.get("dataset_name", "METR-LA"),
        "dataset_version": result.remote_info["commit_sha"],
        "source": {
            "repo_id": result.source.repo_id,
            "label": result.source.label,
            "url": meta.get("source_url") or f"https://huggingface.co/datasets/{result.source.repo_id}",
            "primary_source_url": "https://huggingface.co/datasets/witgaw/METR-LA",
            "alternative_source_url": "https://huggingface.co/datasets/THULab/METR-LA",
            "original_research": "https://github.com/liyaguang/DCRNN",
            "doi": "10.57967/hf/6886",
            "license": meta.get("license") or "MIT",
            "citation": (
                "Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). Diffusion convolutional "
                "recurrent neural network: Data-driven traffic forecasting. ICLR 2018."
            ),
        },
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": result.files,
        "verification": {
            "parquet": result.remote_info.get("parquet_verification", {}),
            "all_files_size_verified": True,
            "sha256_recorded_for_all_files": all(f.get("sha256") for f in result.files),
        },
        "notes": (
            meta.get("notes")
            if meta.get("notes")
            else (
                "Raw files are stored unchanged. The Hugging Face parquet files contain "
                "pre-windowed METR-LA records (12 historical steps and 12 future steps per row)."
                if result.source == PRIMARY
                else "ALTERNATIVE SOURCE USED: TsFile conversion; preprocessing requires TsFile support."
            )
        ),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _log(f"\nManifest written to {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download files even if present")
    parser.add_argument(
        "--source",
        choices=("auto", *SOURCE_PREFERENCE),
        default="auto",
        help=(
            "Source to use. Default 'auto' tries India first, then METR-LA "
            "primary and METR-LA alternative."
        ),
    )
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    previous: dict[str, Any] = {}
    if MANIFEST_PATH.exists():
        try:
            previous = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            _log("WARN: existing manifest is corrupt; it will be regenerated")

    candidate_keys = build_candidates(args.source)
    metr_la_sources = {"primary": PRIMARY, "alternative": ALTERNATIVE}

    errors: list[str] = []
    for index, key in enumerate(candidate_keys):
        try:
            if key == "india":
                source: object = load_india_source()
                _log("PREFERRED SOURCE: a real India dataset is configured; using it first.")
                result = _read_india_source(source)  # type: ignore[arg-type]
            else:
                source = metr_la_sources[key]
                result = _read_source(source, args.force, previous)  # type: ignore[arg-type]
            _write_manifest(result)
            _log(
                f"\nDATASET READY: {result.source.repo_id}, "
                f"{len(result.files)} files, "
                f"{sum(f['size_bytes'] for f in result.files) / 1e6:.1f} MB total"
            )
            return 0
        except IndiaSourceUnavailable as exc:
            errors.append(f"{key}: {exc}")
            _log(f"\nSKIP PREFERRED SOURCE [{key}]: {exc}")
        except Exception as exc:
            errors.append(f"{key}: {exc}")
            _log(f"\nERROR with source [{key}]: {exc}")

        if index < len(candidate_keys) - 1:
            _log(f"Falling back to next preferred source: {candidate_keys[index + 1]} ...")

    _log("\nDATASET DOWNLOAD FAILED for every configured source:")
    for error in errors:
        _log(f"  - {error}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
