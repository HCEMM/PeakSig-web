"""Safe, centralized adapters for the existing Rust executables."""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd

from .config import EngineConfig
from .exceptions import ConfigurationError, EngineExecutionError, OutputSchemaError
from .validation import BedValidationReport, normalize_bed_chromosome_prefix, validate_bed_bytes


ENRICHMENT_COLUMNS = {
    "track_id", "track_name", "query_peaks_total", "track_peaks_total",
    "global_jaccard", "fisher_pvalue", "neg_log10_fisher_pvalue",
    "odds_ratio", "giggle_score",
}


class MatrixMode(str, Enum):
    BINARY = "binary"
    JACCARD = "jaccard"
    COVERAGE = "coverage"
    JACCARD_X_COVERAGE = "jaccard_x_coverage"


@dataclass(frozen=True)
class EngineRun:
    command: tuple[str, ...]
    elapsed_seconds: float
    stderr: str
    validation: BedValidationReport


@dataclass(frozen=True)
class EnrichmentResult:
    table: pd.DataFrame
    run: EngineRun


@dataclass(frozen=True)
class MatrixResult:
    entries: pd.DataFrame
    rows: pd.DataFrame
    columns: pd.DataFrame
    run: EngineRun


class PeakSigEngine:
    """Execute PeakSig without depending on the process working directory."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    @staticmethod
    def _require_file(path: Path, label: str, *, executable: bool = False) -> Path:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise ConfigurationError(f"{label} not found: {resolved}")
        if executable and not resolved.stat().st_mode & 0o111:
            raise ConfigurationError(f"{label} is not executable: {resolved}")
        return resolved

    def _execute(self, command: list[str]) -> tuple[subprocess.CompletedProcess[str], float]:
        started = time.perf_counter()
        process_environment = os.environ.copy()
        # Rayon otherwise defaults to every visible server core. Keep each
        # user-triggered PeakSig process within the deployment allocation.
        process_environment["RAYON_NUM_THREADS"] = str(self.config.max_threads)
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.config.timeout_seconds,
                shell=False,
                env=process_environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(
                f"PeakSig exceeded the {self.config.timeout_seconds:g}-second time limit."
            ) from exc
        except OSError as exc:
            raise EngineExecutionError(f"PeakSig could not be started: {exc}") from exc
        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            detail = completed.stderr.strip() or "No diagnostic output was produced."
            raise EngineExecutionError(
                f"PeakSig exited with code {completed.returncode}: {detail[-4000:]}"
            )
        return completed, elapsed

    def enrichment(self, database: str | Path, bed_bytes: bytes) -> EnrichmentResult:
        binary = self._require_file(self.config.binary, "PeakSig enrichment executable", executable=True)
        db_path = self._require_file(Path(database), "PeakSig database")
        bed_bytes, _ = normalize_bed_chromosome_prefix(bed_bytes)
        validation = validate_bed_bytes(
            bed_bytes, max_bytes=self.config.max_upload_bytes, max_intervals=self.config.max_intervals
        )
        with tempfile.TemporaryDirectory(prefix="peaksig-") as directory:
            query = Path(directory) / "query.bed"
            query.write_bytes(bed_bytes)
            command = [str(binary), str(db_path), str(query)]
            completed, elapsed = self._execute(command)
        try:
            table = pd.read_csv(io.StringIO(completed.stdout), sep="\t")
        except Exception as exc:
            raise OutputSchemaError("PeakSig enrichment output is not valid TSV.") from exc
        missing = ENRICHMENT_COLUMNS - set(table.columns)
        if missing:
            raise OutputSchemaError(f"PeakSig output is missing columns: {', '.join(sorted(missing))}")
        return EnrichmentResult(
            table=table,
            run=EngineRun(tuple(command), elapsed, completed.stderr, validation),
        )

    def matrix(
        self,
        database: str | Path,
        bed_bytes: bytes,
        mode: MatrixMode = MatrixMode.BINARY,
        *,
        include_track_stats: bool = False,
    ) -> MatrixResult:
        binary = self._require_file(self.config.matrix_binary, "PeakSig matrix executable", executable=True)
        db_path = self._require_file(Path(database), "PeakSig database")
        bed_bytes, _ = normalize_bed_chromosome_prefix(bed_bytes)
        validation = validate_bed_bytes(
            bed_bytes, max_bytes=self.config.max_upload_bytes, max_intervals=self.config.max_intervals
        )
        if not isinstance(mode, MatrixMode):
            try:
                mode = MatrixMode(mode)
            except ValueError as exc:
                raise ConfigurationError(f"Unsupported matrix mode: {mode}") from exc
        with tempfile.TemporaryDirectory(prefix="peaksig-matrix-") as directory:
            root = Path(directory)
            query, matrix, rows, columns = (
                root / "query.bed", root / "matrix.tsv", root / "rows.tsv", root / "columns.tsv"
            )
            query.write_bytes(bed_bytes)
            command = [str(binary), str(db_path), str(query), mode.value, str(matrix), str(rows), str(columns)]
            if include_track_stats:
                command.append("--include-track-stats")
            completed, elapsed = self._execute(command)
            try:
                entry_df = pd.read_csv(matrix, sep="\t")
                row_df = pd.read_csv(rows, sep="\t")
                column_df = pd.read_csv(columns, sep="\t")
            except Exception as exc:
                raise OutputSchemaError("PeakSig matrix output files are missing or malformed.") from exc
        column_fields = {"col_id", "track_name"}
        if include_track_stats:
            column_fields.update(("track_bins_total", "is_candidate"))
        expected = [({"row_id", "col_id", "score"}, entry_df, "matrix"),
                    ({"row_id", "name"}, row_df, "rows"),
                    (column_fields, column_df, "columns")]
        for required, frame, label in expected:
            missing = required - set(frame.columns)
            if missing:
                raise OutputSchemaError(f"PeakSig {label} output is missing: {', '.join(sorted(missing))}")
        if not entry_df.empty:
            if entry_df["row_id"].max() >= len(row_df) or entry_df["col_id"].max() >= len(column_df):
                raise OutputSchemaError("Sparse matrix contains row or column identifiers outside its mappings.")
        return MatrixResult(
            entries=entry_df,
            rows=row_df.sort_values("row_id"),
            columns=column_df.sort_values("col_id"),
            run=EngineRun(tuple(command), elapsed, completed.stderr, validation),
        )


def matrix_to_dense(result: MatrixResult) -> pd.DataFrame:
    """Materialize a matrix only when a UI workflow explicitly needs dense data."""
    import numpy as np
    from scipy.sparse import csr_matrix

    shape = (len(result.rows), len(result.columns))
    if result.entries.empty:
        values = np.zeros(shape, dtype=float)
    else:
        sparse = csr_matrix(
            (result.entries["score"], (result.entries["row_id"], result.entries["col_id"])), shape=shape
        )
        values = sparse.toarray()
    return pd.DataFrame(
        values,
        index=result.rows["name"].to_numpy(),
        columns=result.columns["track_name"].to_numpy(),
    )
