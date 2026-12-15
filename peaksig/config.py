"""Environment-aware paths and conservative execution limits."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOL_ROOT = Path(os.environ.get("PEAKSIG_TOOL_DIR", PACKAGE_ROOT.parent / "peaksig_tool")).expanduser()


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


@dataclass(frozen=True)
class EngineConfig:
    """Resolved external-engine configuration.

    Environment variables make deployments portable without changing source:
    ``PEAKSIG_BINARY``, ``PEAKSIG_MATRIX_BINARY``, and ``PEAKSIG_DB_DIR``.
    """

    binary: Path = _env_path("PEAKSIG_BINARY", DEFAULT_TOOL_ROOT / "target/release/peaksig")
    matrix_binary: Path = _env_path(
        "PEAKSIG_MATRIX_BINARY", DEFAULT_TOOL_ROOT / "target/release/peaksig_matrix"
    )
    database_dir: Path = _env_path(
        "PEAKSIG_DB_DIR", PACKAGE_ROOT / "example_runtime" / "databases"
    )
    timeout_seconds: float = float(os.environ.get("PEAKSIG_TIMEOUT_SECONDS", "300"))
    max_upload_bytes: int = int(os.environ.get("PEAKSIG_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
    max_intervals: int = int(os.environ.get("PEAKSIG_MAX_INTERVALS", "1000000"))
    max_threads: int = min(8, max(1, int(os.environ.get("PEAKSIG_MAX_THREADS", "8"))))

