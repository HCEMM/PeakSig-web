"""Opt-in, server-side usage counters. No per-run records or user identifiers."""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import time
from bisect import bisect_right
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .exceptions import InputValidationError

WORKFLOWS = {
    "region_enrichment": ("Reference Enrichment", "Enrichment submission"),
    "gene_centric": ("Gene-Centric Enrichment", "Enrichment submission"),
    "single_locus": ("Locus Explorer", "Locus search"),
    "multi_sample": ("Pattern Enrichment", "Prototype assignment"),
    "pseudobulk": ("[Pseudo]bulk Profiling", "Peak clustering"),
    "gwas": ("Epigenetic Context Explorer", "Unsupervised clustering or supervised significance testing"),
    "tcga": ("TCGA Expression Explorer", "Kaplan–Meier analysis"),
}
RUNTIME_EDGES = (0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800)
RETENTION_WEEKS = 26

_LOG = logging.getLogger(__name__)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS weekly_usage (
    week_start TEXT NOT NULL,
    workflow TEXT NOT NULL,
    succeeded INTEGER NOT NULL CHECK (succeeded IN (0, 1)),
    runtime_bucket INTEGER NOT NULL,
    runs INTEGER NOT NULL,
    PRIMARY KEY (week_start, workflow, succeeded, runtime_bucket)
) WITHOUT ROWID
"""


def usage_db_path() -> Path | None:
    """Collection defaults to off. Operators provide an absolute private path."""
    raw = os.environ.get("PEAKSIG_USAGE_DB", "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError("PEAKSIG_USAGE_DB must be an absolute path")
    return path


def week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def record_run(workflow: str, *, succeeded: bool, elapsed: float) -> None:
    """Increment one aggregate cell; never persist an exact duration or error."""
    if workflow not in WORKFLOWS or not math.isfinite(elapsed) or elapsed < 0:
        return
    try:
        path = usage_db_path()
        if path is None:
            return
        # Create with restrictive permissions even if the service has a permissive umask.
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)

        week = week_start(datetime.now(timezone.utc).date())
        oldest = week - timedelta(weeks=RETENTION_WEEKS - 1)
        bucket = bisect_right(RUNTIME_EDGES, elapsed) - 1 if succeeded else -1
        with closing(sqlite3.connect(path, timeout=1.0)) as db, db:
            db.execute(_SCHEMA)
            db.execute(
                """
                INSERT INTO weekly_usage VALUES (?, ?, ?, ?, 1)
                ON CONFLICT (week_start, workflow, succeeded, runtime_bucket)
                DO UPDATE SET runs = runs + 1
                """,
                (week.isoformat(), workflow, int(succeeded), bucket),
            )
            db.execute("DELETE FROM weekly_usage WHERE week_start < ?", (oldest.isoformat(),))
    except (OSError, sqlite3.Error, ValueError):
        # The analytics store must never break an analysis. Do not log paths or exception data.
        _LOG.warning("PeakSig could not update its aggregate usage counters.")


class UsageRun:
    """Time one analysis attempt. Supports both context-manager and try/except call sites."""

    def __init__(self, workflow: str):
        self.workflow = workflow
        self._started = time.perf_counter()
        self._finished = False

    def finish(self, *, succeeded: bool) -> None:
        if self._finished:
            return
        self._finished = True
        record_run(self.workflow, succeeded=succeeded, elapsed=time.perf_counter() - self._started)

    def fail(self, error: Exception) -> None:
        # Validation errors aren't failed computations. The exception itself is never recorded.
        if isinstance(error, InputValidationError):
            self.skip()
        else:
            self.finish(succeeded=False)

    def skip(self) -> None:
        """Ignore an attempt that did not have analyzable inputs."""
        self._finished = True

    def __enter__(self) -> UsageRun:
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc is None:
            self.finish(succeeded=True)
        elif isinstance(exc, Exception):
            self.fail(exc)
        # Streamlit reruns/stops and other BaseExceptions are not failed runs.
        return False


def read_weekly_usage() -> list[tuple[str, str, int, int, int]]:
    """Read retained aggregate rows without opening the store for writes."""
    path = usage_db_path()
    if path is None or not path.is_file():
        return []
    oldest = week_start(datetime.now(timezone.utc).date()) - timedelta(weeks=RETENTION_WEEKS - 1)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1.0)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'weekly_usage'").fetchone() is None:
            return []
        return db.execute(
            """SELECT week_start, workflow, succeeded, runtime_bucket, runs
               FROM weekly_usage WHERE week_start >= ?""",
            (oldest.isoformat(),),
        ).fetchall()


def percentile_range(bucket_counts: dict[int, int], quantile: float) -> str:
    """Return a percentile's bucket instead of implying exact raw timings."""
    total = sum(bucket_counts.values())
    if not total:
        return "—"
    rank = max(1, math.ceil(quantile * total))
    for bucket, count in sorted(bucket_counts.items()):
        rank -= count
        if rank <= 0:
            lower = RUNTIME_EDGES[bucket]
            if bucket + 1 == len(RUNTIME_EDGES):
                return f"≥{lower:g} s"
            return f"{lower:g}–<{RUNTIME_EDGES[bucket + 1]:g} s"
    return "—"
