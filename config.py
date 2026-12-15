"""PeakSig database and shared-resource configuration.

``databases/database_registry.json`` is the authoritative application manifest.
Paths are resolved relative to the active database directory, which can be
replaced with ``PEAKSIG_DB_DIR``. ``PEAKSIG_BEDXP2_DIR`` can point just the
BEDXP2 indexes at a separate directory, such as a RAM disk.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


APP_ROOT = Path(__file__).resolve().parent
BUNDLED_DB_DIR = APP_ROOT / "databases"
EXAMPLE_DB_DIR = APP_ROOT / "example_runtime" / "databases"


def _select_database_dir() -> Path:
    configured = os.environ.get("PEAKSIG_DB_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    for candidate in (EXAMPLE_DB_DIR, BUNDLED_DB_DIR):
        if candidate.exists():
            return candidate.resolve()
    return BUNDLED_DB_DIR.resolve()


DB_BASE_PATH = _select_database_dir()
DB_BASE_DIR = str(DB_BASE_PATH)  # Backward-compatible public value.


def _select_registry_path() -> Path:
    configured = os.environ.get("PEAKSIG_DB_REGISTRY")
    if configured:
        return Path(configured).expanduser().resolve()
    active_registry = DB_BASE_PATH / "database_registry.json"
    if active_registry.is_file():
        return active_registry
    return (BUNDLED_DB_DIR / "database_registry.json").resolve()


DATABASE_REGISTRY_PATH = _select_registry_path()


def _load_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"PeakSig database registry was not found: {path}. "
            "Set PEAKSIG_DB_REGISTRY or install databases/database_registry.json."
        )
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid PeakSig database registry {path}: {exc}") from exc
    if not isinstance(registry.get("databases"), list) or not registry["databases"]:
        raise ValueError(f"PeakSig registry {path} has no database entries")
    return registry


database_registry = _load_registry(DATABASE_REGISTRY_PATH)


def _resolve_database_path(value: str | os.PathLike[str]) -> str:
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else DB_BASE_PATH / path).resolve())


def _resolve_bedxp2_path(value: str | os.PathLike[str]) -> str:
    directory = os.environ.get("PEAKSIG_BEDXP2_DIR")
    if directory:
        candidate = Path(directory).expanduser() / Path(value).name
        if candidate.is_file():
            return str(candidate.resolve())
    return _resolve_database_path(value)


def _build_database_config() -> dict[str, dict[str, Any]]:
    config: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    for raw_entry in database_registry["databases"]:
        if not isinstance(raw_entry, dict):
            raise ValueError("Every PeakSig registry database entry must be an object")
        entry = dict(raw_entry)
        database_id_value = str(entry.get("id", "")).strip()
        label = str(entry.get("label", "")).strip()
        if not database_id_value or not label:
            raise ValueError("Every PeakSig registry database requires non-empty id and label")
        if database_id_value in seen_ids:
            raise ValueError(f"Duplicate PeakSig database id: {database_id_value}")
        if label in config:
            raise ValueError(f"Duplicate PeakSig database label: {label}")
        seen_ids.add(database_id_value)

        for required in ("bedxp2", "metadata", "annotation", "tracks"):
            if not entry.get(required):
                raise ValueError(f"Database {database_id_value!r} is missing {required!r}")

        entry["path"] = _resolve_bedxp2_path(entry["bedxp2"])
        entry["metadata"] = _resolve_database_path(entry["metadata"])
        entry["annotation"] = _resolve_database_path(entry["annotation"])
        entry["tracks"] = _resolve_database_path(entry["tracks"])
        # Existing workflow code asks for ``map``. It now points to metadata;
        # load_database_mapping supplements it with the annotation table.
        entry["map"] = entry["metadata"]
        entry["defaults"] = dict(entry.get("defaults") or {})
        config[label] = entry
    return config


db_config = _build_database_config()
db_config_by_id = {entry["id"]: entry for entry in db_config.values()}


def database_id(database_name: str | None) -> str | None:
    """Return the stable registry ID for a displayed database label."""
    if database_name is None:
        return None
    entry = db_config.get(str(database_name))
    if entry:
        return str(entry["id"])
    normalized = " ".join(str(database_name).strip().casefold().split())
    for label, candidate in db_config.items():
        if " ".join(label.casefold().split()) == normalized:
            return str(candidate["id"])
    return None


def database_defaults(database_name: str | None) -> dict[str, Any]:
    entry = db_config.get(str(database_name), {})
    return dict(entry.get("defaults") or {})


def genome_resource_path(resource: str, genome: str | None = None) -> str:
    selected_genome = genome or database_registry.get("default_genome")
    genome_entry = (database_registry.get("genomes") or {}).get(selected_genome, {})
    value = genome_entry.get(resource)
    if not value:
        raise KeyError(f"Genome resource {resource!r} is not configured for {selected_genome!r}")
    return _resolve_database_path(value)


def application_resource_path(resource: str) -> str:
    value = (database_registry.get("application_resources") or {}).get(resource)
    if not value:
        raise KeyError(f"Application resource {resource!r} is not configured")
    return _resolve_database_path(value)


DEFAULT_GENOME = str(database_registry.get("default_genome", "hg38"))
