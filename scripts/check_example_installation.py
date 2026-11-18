#!/usr/bin/env python3
"""Validate the sibling-tool/example-database PeakSig website layout."""

from __future__ import annotations

import json
import os
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
TOOL_ROOT = Path(os.environ.get("PEAKSIG_TOOL_DIR", APP_ROOT.parent / "peaksig_tool"))
DB_ROOT = Path(
    os.environ.get("PEAKSIG_DB_DIR", APP_ROOT / "example_runtime" / "databases")
)


def main() -> int:
    errors = []
    for binary in (
        TOOL_ROOT / "target" / "release" / "peaksig",
        TOOL_ROOT / "target" / "release" / "peaksig_matrix",
    ):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            errors.append(f"Missing executable: {binary}")

    registry_path = DB_ROOT / "database_registry.json"
    if not registry_path.is_file():
        errors.append(f"Missing registry: {registry_path}")
        registry = {"databases": []}
    else:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    for entry in registry.get("databases", []):
        for key in ("bedxp2", "tracks", "metadata", "annotation"):
            path = DB_ROOT / entry[key]
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"{entry['id']} is missing {key}: {path}")

    print(f"PeakSig Website: {APP_ROOT}")
    print(f"PeakSig tool: {TOOL_ROOT}")
    print(f"Example databases: {DB_ROOT}")
    if errors:
        print("\nExample installation is incomplete:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Example installation: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
