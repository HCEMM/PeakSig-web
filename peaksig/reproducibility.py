"""Portable analysis provenance manifests."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build_manifest(
    *,
    analysis_type: str,
    input_name: str,
    input_bytes: bytes,
    database_path: Path,
    parameters: Mapping[str, Any],
    engine_path: Path,
    engine_elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    try:
        app_version = version("peaksig")
    except PackageNotFoundError:
        app_version = "development"
    stat = database_path.stat()
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": analysis_type,
        "input": {"name": input_name, "size_bytes": len(input_bytes), "sha256": sha256_bytes(input_bytes)},
        "reference_database": {
            "name": database_path.name,
            "path": str(database_path.resolve()),
            "size_bytes": stat.st_size,
            "modified_at_ns": stat.st_mtime_ns,
            "assembly": "hg38",
        },
        "parameters": dict(parameters),
        "software": {
            "peaksig": app_version,
            "python": platform.python_version(),
            "engine_path": str(engine_path.resolve()),
        },
        "engine_elapsed_seconds": engine_elapsed_seconds,
    }


def manifest_json(manifest: Mapping[str, Any]) -> bytes:
    return json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
