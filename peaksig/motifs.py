"""Motif analysis backend for PeakSig.

The module deliberately has no Streamlit dependency. GimmeMotifs is imported
lazily so the rest of PeakSig remains usable when the optional motif runtime is
not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence
import hashlib
import os
import re
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from config import application_resource_path, genome_resource_path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOTIF_FILE = Path(application_resource_path("motif_jaspar"))
MOTIF_DATABASE_NAME = "JASPAR CORE vertebrates"
MOTIF_DATABASE_VERSION = "2024"


class MotifAnalysisError(ValueError):
    """A user-correctable motif analysis error."""


@dataclass(frozen=True)
class Region:
    region_id: str
    chrom: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class MotifScanResult:
    binary: pd.DataFrame
    counts: pd.DataFrame
    scores: pd.DataFrame
    positions: pd.DataFrame
    thresholds: pd.DataFrame
    settings: dict


@dataclass
class VariantMotifResult:
    scores: pd.DataFrame
    paired_matrix: pd.DataFrame
    delta_matrix: pd.DataFrame
    categorical_matrix: pd.DataFrame
    settings: dict


def _configure_motif_cache() -> Path:
    """Route third-party caches to a writable, PeakSig-specific directory.

    GimmeMotifs imports genomepy, which otherwise creates a lock in the user's
    platform cache directory at import time. A task-local cache also makes the
    backend work in containers and read-only deployments without changing HOME.
    """
    cache_root = Path(tempfile.gettempdir()) / "peaksig-motif-cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    import appdirs
    import xdg

    original_user_cache_dir = getattr(appdirs, "_peaksig_original_user_cache_dir", appdirs.user_cache_dir)
    appdirs._peaksig_original_user_cache_dir = original_user_cache_dir

    def peaksig_user_cache_dir(appname=None, *args, **kwargs):
        if appname == "genomepy":
            path = cache_root / "genomepy"
            path.mkdir(parents=True, exist_ok=True)
            return str(path)
        return original_user_cache_dir(appname, *args, **kwargs)

    appdirs.user_cache_dir = peaksig_user_cache_dir
    xdg.XDG_CACHE_HOME = str(cache_root)
    xdg.XDG_CONFIG_HOME = str(cache_root / "config")
    Path(xdg.XDG_CONFIG_HOME).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    return cache_root


def _import_gimmemotifs():
    _configure_motif_cache()
    import gimmemotifs
    import xxhash

    if not getattr(xxhash, "_peaksig_accepts_text", False):
        original_xxh64 = xxhash.xxh64

        def xxh64_text_compatible(value=b"", *args, **kwargs):
            if isinstance(value, str):
                value = value.encode("utf-8")
            return original_xxh64(value, *args, **kwargs)

        xxhash.xxh64 = xxh64_text_compatible
        xxhash._peaksig_accepts_text = True

    return gimmemotifs


def resolve_hg38_fasta(explicit_path: str | None = None) -> str | None:
    """Resolve an indexed hg38 FASTA without silently downloading a genome."""
    candidates = [
        explicit_path,
        os.environ.get("PEAKSIG_HG38_FASTA"),
        genome_resource_path("fasta", "hg38"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    return None


def motif_backend_status() -> tuple[bool, str]:
    try:
        _import_gimmemotifs()
        import pysam  # noqa: F401
    except Exception as exc:
        return False, f"GimmeMotifs runtime is unavailable: {exc}"
    if not DEFAULT_MOTIF_FILE.is_file():
        return False, f"Motif database is missing: {DEFAULT_MOTIF_FILE}"
    return True, "GimmeMotifs and JASPAR 2024 are available."


@lru_cache(maxsize=4)
def load_motif_catalog(motif_file: str = str(DEFAULT_MOTIF_FILE)) -> pd.DataFrame:
    """Read searchable motif IDs and TF names from a JASPAR batch file."""
    rows = []
    with open(motif_file, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(">"):
                continue
            fields = line[1:].rstrip("\n").split("\t", 1)
            motif_id = fields[0].strip()
            factor = fields[1].strip() if len(fields) > 1 else motif_id
            rows.append(
                {
                    "motif_id": motif_id,
                    "factor": factor,
                    "label": f"{factor} — {motif_id}",
                    "database": MOTIF_DATABASE_NAME,
                    "version": MOTIF_DATABASE_VERSION,
                }
            )
    if not rows:
        raise MotifAnalysisError(f"No motifs were found in {motif_file}.")
    return pd.DataFrame(rows).sort_values(["factor", "motif_id"], key=lambda col: col.astype(str).str.lower())


_REGION_PATTERN = re.compile(r"^([^:\s]+):(\d+)-(\d+)$")


def parse_region_id(value: str, *, row_number: int | None = None) -> Region:
    match = _REGION_PATTERN.match(str(value).strip())
    where = f" at row {row_number}" if row_number is not None else ""
    if not match:
        raise MotifAnalysisError(f"Invalid region{where}: {value!r}. Expected chr:start-end.")
    chrom, start_text, end_text = match.groups()
    start, end = int(start_text), int(end_text)
    if start < 0 or end <= start:
        raise MotifAnalysisError(f"Invalid half-open coordinates{where}: {value!r}.")
    return Region(str(value).strip(), chrom, start, end)


def regions_from_ids(values: Iterable[str]) -> list[Region]:
    seen: dict[str, int] = {}
    regions: list[Region] = []
    for row_number, value in enumerate(values, start=1):
        region = parse_region_id(str(value), row_number=row_number)
        occurrence = seen.get(region.region_id, 0)
        seen[region.region_id] = occurrence + 1
        if occurrence:
            region = Region(f"{region.region_id}#{occurrence + 1}", region.chrom, region.start, region.end)
        regions.append(region)
    if not regions:
        raise MotifAnalysisError("No genomic regions are available for motif analysis.")
    return regions


def parse_bed_bytes(content: bytes) -> list[Region]:
    if not content:
        raise MotifAnalysisError("The BED input is empty.")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MotifAnalysisError("BED input must be UTF-8 text.") from exc
    regions = []
    seen: dict[str, int] = {}
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith(("#", "track", "browser")):
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            raise MotifAnalysisError(f"BED line {line_number} requires at least three tab-separated columns.")
        try:
            start, end = int(fields[1]), int(fields[2])
        except ValueError as exc:
            raise MotifAnalysisError(f"BED line {line_number} start/end must be integers.") from exc
        supplied_name = fields[3].strip() if len(fields) > 3 else ""
        region_id = supplied_name if supplied_name not in ("", ".") else f"{fields[0]}:{start}-{end}"
        occurrence = seen.get(region_id, 0)
        seen[region_id] = occurrence + 1
        if occurrence:
            region_id = f"{region_id}#{occurrence + 1}"
        if start < 0 or end <= start:
            raise MotifAnalysisError(f"BED line {line_number} must satisfy 0 <= start < end.")
        regions.append(Region(region_id, fields[0].strip(), start, end))
    if not regions:
        raise MotifAnalysisError("The BED input contains no regions.")
    return regions


def regions_to_bed(regions: Sequence[Region]) -> bytes:
    return "".join(f"{r.chrom}\t{r.start}\t{r.end}\t{r.region_id}\n" for r in regions).encode("utf-8")


def expand_regions(regions: Sequence[Region], flank: int) -> list[Region]:
    """Symmetrically extend intervals while preserving IDs and valid starts."""
    if int(flank) < 0:
        raise MotifAnalysisError("Region extension must be non-negative.")
    return [
        Region(region.region_id, region.chrom, max(0, region.start - int(flank)), region.end + int(flank))
        for region in regions
    ]


def ensure_minimum_region_width(regions: Sequence[Region], minimum_width: int) -> list[Region]:
    """Center intervals shorter than ``minimum_width`` without shrinking wider peaks.

    BED coordinates remain 0-based and half-open. At the beginning of a
    chromosome, the window is shifted right so that its requested width is
    retained rather than producing a negative start coordinate.
    """
    width = int(minimum_width)
    if width < 0:
        raise MotifAnalysisError("Minimum region width must be non-negative.")
    if width == 0:
        return list(regions)

    resized: list[Region] = []
    for region in regions:
        if region.length >= width:
            resized.append(region)
            continue
        midpoint = (region.start + region.end) / 2.0
        start = max(0, int(np.floor(midpoint - width / 2.0)))
        resized.append(Region(region.region_id, region.chrom, start, start + width))
    return resized


def _load_selected_motifs(motif_ids: Sequence[str], motif_file: str):
    _import_gimmemotifs()
    from gimmemotifs.motif import read_motifs

    all_motifs = read_motifs(motif_file, fmt="jaspar", as_dict=True)
    missing = [motif_id for motif_id in motif_ids if motif_id not in all_motifs]
    if missing:
        raise MotifAnalysisError(f"Unknown motif ID(s): {', '.join(missing)}")
    return [all_motifs[motif_id] for motif_id in motif_ids]


def _ensure_gimme_hash_compatibility(motifs) -> None:
    """Populate motif hashes compatibly with xxhash 4, which requires bytes.

    GimmeMotifs 0.18.4 passes a string to ``xxhash.xxh64`` while calculating
    FPR-threshold cache keys. Older xxhash releases accepted that value; newer
    releases raise ``TypeError``. Precomputing the identical byte-based digest
    keeps GimmeMotifs' cache semantics without modifying the installed package.
    """
    import xxhash

    for motif in motifs:
        if not getattr(motif, "_hash", None):
            motif._hash = xxhash.xxh64(motif._ppm_to_str(3).encode("utf-8")).hexdigest()


def _open_fasta(fasta_path: str):
    import pysam

    fasta = Path(fasta_path)
    if not fasta.is_file():
        raise MotifAnalysisError(f"Reference FASTA does not exist: {fasta_path}")
    if not Path(f"{fasta_path}.fai").is_file():
        raise MotifAnalysisError(f"Reference FASTA index is missing: {fasta_path}.fai")
    return pysam.FastaFile(str(fasta))


def _resolve_chromosome(chrom: str, references: set[str]) -> str | None:
    if chrom in references:
        return chrom
    alternate = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
    return alternate if alternate in references else None


def extract_region_sequences(regions: Sequence[Region], fasta_path: str) -> tuple[dict[str, str], list[str]]:
    sequences: dict[str, str] = {}
    invalid: list[str] = []
    with _open_fasta(fasta_path) as fasta:
        references = set(fasta.references)
        lengths = dict(zip(fasta.references, fasta.lengths))
        for region in regions:
            chrom = _resolve_chromosome(region.chrom, references)
            if chrom is None or region.end > lengths[chrom]:
                invalid.append(region.region_id)
                continue
            sequence = fasta.fetch(chrom, region.start, region.end).upper()
            if len(sequence) != region.length:
                invalid.append(region.region_id)
                continue
            sequences[region.region_id] = sequence
    return sequences, invalid


def _prepare_scanner(
    motifs,
    fasta_path: str,
    region_length: int,
    *,
    fpr: float,
    gc_matched: bool,
    background_n: int,
    random_seed: int,
    ncpus: int,
    background_sequences: dict[str, str] | None = None,
    threshold_fraction: float | None = None,
):
    _import_gimmemotifs()
    from gimmemotifs.fasta import Fasta
    from gimmemotifs.scanner import Scanner

    _ensure_gimme_hash_compatibility(motifs)
    scanner = Scanner(ncpus=max(1, int(ncpus)), random_state=np.random.RandomState(random_seed), progress=False)
    scanner.set_motifs(motifs)
    scanner.set_genome(fasta_path)
    if threshold_fraction is not None:
        if not (0 < float(threshold_fraction) < 1):
            raise MotifAnalysisError("The normalized motif threshold must be between 0 and 1.")
        scanner.set_threshold(threshold=float(threshold_fraction))
        return scanner
    if background_sequences:
        scanner.background = Fasta(fdict=background_sequences)
        digest = hashlib.sha256()
        for name, sequence in sorted(background_sequences.items()):
            digest.update(name.encode("utf-8"))
            digest.update(sequence.encode("ascii", errors="ignore"))
        scanner.background_hash = f"peaksig-user-background:{digest.hexdigest()}:{random_seed}"
        scanner.gc_bins = [(0, 1)]
    else:
        scanner.set_background(
            genome=fasta_path,
            size=max(1, int(region_length)),
            nseq=max(500, int(background_n)),
            gc=bool(gc_matched),
        )
    scanner.set_threshold(fpr=float(fpr))
    return scanner


def _calibrated_thresholds(scanner, sequences: Sequence[str], random_seed: int) -> dict[str, float]:
    """Resolve the effective motif thresholds for one analyzed sequence set."""
    scanner.random_state = np.random.RandomState(random_seed)
    values = scanner.get_gc_thresholds(list(sequences))
    # Reset so Scanner.scan() samples the same GC-weighted background rows.
    scanner.random_state = np.random.RandomState(random_seed)
    return {
        motif_id: float(value) if value is not None and np.isfinite(value) else float("inf")
        for motif_id, value in values.items()
    }


def _threshold_table(motifs, thresholds: dict[str, float], fpr: float) -> pd.DataFrame:
    rows = []
    for motif in motifs:
        raw = thresholds[motif.id]
        denominator = max(float(motif.max_score - motif.min_score), np.finfo(float).eps)
        normalized = np.nan if not np.isfinite(raw) else np.clip((raw - motif.min_score) / denominator, 0, 1)
        rows.append({
            "motif_id": motif.id,
            "fpr": float(fpr),
            "raw_score_threshold": raw,
            "normalized_score_threshold": normalized,
        })
    return pd.DataFrame(rows)


def scan_regions(
    regions: Sequence[Region],
    motif_ids: Sequence[str],
    fasta_path: str,
    *,
    motif_file: str = str(DEFAULT_MOTIF_FILE),
    fpr: float = 0.01,
    gc_matched: bool = True,
    background_n: int = 5000,
    random_seed: int = 42,
    ncpus: int = 1,
    max_matches_per_motif: int = 1000,
    background_regions: Sequence[Region] | None = None,
    threshold_fraction: float | None = None,
) -> MotifScanResult:
    """Scan both strands and return binary, count, normalized-score and BED-like outputs.

    ``scores`` contain the best normalized PWM score in [0, 1], including
    subthreshold matches. Significance is represented independently in
    ``binary`` and ``counts``. Invalid regions have missing scores.
    """
    if not (1 <= len(motif_ids) <= 10):
        raise MotifAnalysisError("Select between 1 and 10 motifs.")
    if not (0 < fpr < 1):
        raise MotifAnalysisError("FPR must be between 0 and 1.")

    motifs = _load_selected_motifs(motif_ids, motif_file)
    motif_lookup = {motif.id: motif for motif in motifs}
    catalog = load_motif_catalog(motif_file).set_index("motif_id")
    sequences, invalid_regions = extract_region_sequences(regions, fasta_path)
    if not sequences:
        raise MotifAnalysisError("None of the regions could be retrieved from the selected reference genome.")

    longest_motif = max(len(motif) for motif in motifs)
    too_short_regions = [region_id for region_id, sequence in sequences.items() if len(sequence) < longest_motif]
    sequences = {
        region_id: sequence
        for region_id, sequence in sequences.items()
        if len(sequence) >= longest_motif
    }

    region_ids = [region.region_id for region in regions]
    if not sequences:
        binary = pd.DataFrame(0, index=region_ids, columns=list(motif_ids), dtype=np.uint8)
        counts = pd.DataFrame(0, index=region_ids, columns=list(motif_ids), dtype=np.int32)
        scores = pd.DataFrame(np.nan, index=region_ids, columns=list(motif_ids), dtype=float)
        positions = pd.DataFrame(columns=[
            "chrom", "start", "end", "name", "score", "strand", "region_id",
            "motif_id", "factor", "normalized_score", "threshold_raw", "threshold_normalized",
        ])
        settings = {
            "backend": "GimmeMotifs",
            "motif_database": MOTIF_DATABASE_NAME,
            "motif_database_version": MOTIF_DATABASE_VERSION,
            "genome_assembly": "hg38",
            "reference_fasta": str(Path(fasta_path).resolve()),
            "fpr": float(fpr),
            "threshold_mode": "not calibrated; every region was shorter than the longest selected motif",
            "normalized_threshold": float(threshold_fraction) if threshold_fraction is not None else None,
            "gc_matched_threshold_background": bool(gc_matched),
            "background_sequences": 0,
            "random_seed": int(random_seed),
            "both_strands": True,
            "invalid_regions": invalid_regions,
            "too_short_regions": too_short_regions,
            "longest_selected_motif_bp": longest_motif,
            "count_cap_per_region_motif": int(max_matches_per_motif),
            "score_definition": "No score: the input interval is shorter than at least one selected motif.",
        }
        return MotifScanResult(binary, counts, scores, positions, pd.DataFrame(), settings)

    background_sequences = None
    if background_regions:
        background_sequences, _ = extract_region_sequences(background_regions, fasta_path)
        background_sequences = {
            region_id: sequence
            for region_id, sequence in background_sequences.items()
            if len(sequence) >= longest_motif
        }
        if not background_sequences:
            raise MotifAnalysisError("No valid background sequences could be retrieved.")

    median_length = int(np.median([len(sequence) for sequence in sequences.values()]))
    scanner = _prepare_scanner(
        motifs,
        fasta_path,
        median_length,
        fpr=fpr,
        gc_matched=gc_matched,
        background_n=background_n,
        random_seed=random_seed,
        ncpus=ncpus,
        background_sequences=background_sequences,
        threshold_fraction=threshold_fraction,
    )

    _import_gimmemotifs()
    from gimmemotifs.fasta import Fasta
    from gimmemotifs.scanner import Scanner

    sequence_fasta = Fasta(fdict=sequences)
    effective_thresholds = _calibrated_thresholds(scanner, sequence_fasta.seqs, random_seed)
    significant = dict(
        scanner.scan(
            sequence_fasta,
            nreport=max(1, int(max_matches_per_motif)),
            scan_rc=True,
            return_id=True,
        )
    )

    best_scanner = Scanner(ncpus=max(1, int(ncpus)), random_state=np.random.RandomState(random_seed), progress=False)
    best_scanner.set_motifs(motifs)
    best_scanner.set_threshold(threshold=0.0)
    best = dict(best_scanner.scan(sequence_fasta, nreport=1, scan_rc=True, return_id=True))

    binary = pd.DataFrame(0, index=region_ids, columns=list(motif_ids), dtype=np.uint8)
    counts = pd.DataFrame(0, index=region_ids, columns=list(motif_ids), dtype=np.int32)
    scores = pd.DataFrame(np.nan, index=region_ids, columns=list(motif_ids), dtype=float)
    position_rows = []
    region_lookup = {region.region_id: region for region in regions}

    for region_id, sequence in sequences.items():
        region = region_lookup[region_id]
        sig_by_motif = significant.get(region_id, [[] for _ in motif_ids])
        best_by_motif = best.get(region_id, [[] for _ in motif_ids])
        for motif_index, motif_id in enumerate(motif_ids):
            motif = motif_lookup[motif_id]
            matches = sig_by_motif[motif_index]
            binary.loc[region_id, motif_id] = int(bool(matches))
            counts.loc[region_id, motif_id] = len(matches)
            if best_by_motif[motif_index]:
                raw_best = float(best_by_motif[motif_index][0][0])
                denominator = max(float(motif.max_score - motif.min_score), np.finfo(float).eps)
                scores.loc[region_id, motif_id] = np.clip((raw_best - motif.min_score) / denominator, 0.0, 1.0)

            threshold_raw = effective_thresholds[motif_id]
            threshold_normalized = np.clip(
                (threshold_raw - motif.min_score) / max(motif.max_score - motif.min_score, np.finfo(float).eps),
                0.0,
                1.0,
            )
            for raw_score, offset, strand in matches:
                match_start = region.start + int(offset)
                position_rows.append(
                    {
                        "chrom": region.chrom,
                        "start": match_start,
                        "end": match_start + len(motif),
                        "name": f"{motif_id}:{catalog.loc[motif_id, 'factor']}",
                        "score": float(raw_score),
                        "strand": "+" if int(strand) == 1 else "-",
                        "region_id": region_id,
                        "motif_id": motif_id,
                        "factor": catalog.loc[motif_id, "factor"],
                        "normalized_score": np.clip(
                            (float(raw_score) - motif.min_score)
                            / max(motif.max_score - motif.min_score, np.finfo(float).eps),
                            0.0,
                            1.0,
                        ),
                        "threshold_raw": threshold_raw,
                        "threshold_normalized": threshold_normalized,
                    }
                )

    positions = pd.DataFrame(position_rows, columns=[
        "chrom", "start", "end", "name", "score", "strand", "region_id",
        "motif_id", "factor", "normalized_score", "threshold_raw", "threshold_normalized",
    ])
    threshold_table = _threshold_table(motifs, effective_thresholds, fpr)
    settings = {
        "backend": "GimmeMotifs",
        "motif_database": MOTIF_DATABASE_NAME,
        "motif_database_version": MOTIF_DATABASE_VERSION,
        "genome_assembly": "hg38",
        "reference_fasta": str(Path(fasta_path).resolve()),
        "fpr": float(fpr),
        "threshold_mode": "normalized fixed threshold" if threshold_fraction is not None else "motif-specific FPR",
        "normalized_threshold": float(threshold_fraction) if threshold_fraction is not None else None,
        "gc_matched_threshold_background": bool(gc_matched),
        "background_sequences": len(background_sequences) if background_sequences else int(background_n),
        "random_seed": int(random_seed),
        "both_strands": True,
        "invalid_regions": invalid_regions,
        "too_short_regions": too_short_regions,
        "longest_selected_motif_bp": longest_motif,
        "count_cap_per_region_motif": int(max_matches_per_motif),
        "score_definition": "Best PWM log-odds score normalized between each motif's theoretical minimum and maximum; subthreshold best matches retained.",
    }
    return MotifScanResult(binary, counts, scores, positions, threshold_table, settings)


def run_binary_motif_enrichment(
    binary: pd.DataFrame,
    groups: pd.Series,
    comparisons: Sequence[tuple[str, Sequence[str], Sequence[str]]],
    *,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Fisher tests for named target/control group comparisons with global BH FDR."""
    aligned_groups = groups.reindex(binary.index)
    rows = []
    for comparison_name, target_groups, control_groups in comparisons:
        target_mask = aligned_groups.isin(list(target_groups))
        control_mask = aligned_groups.isin(list(control_groups))
        if not target_mask.any() or not control_mask.any():
            continue
        for motif_id in binary.columns:
            target_values = binary.loc[target_mask, motif_id].fillna(0).astype(bool)
            control_values = binary.loc[control_mask, motif_id].fillna(0).astype(bool)
            table = [
                [int(target_values.sum()), int((~target_values).sum())],
                [int(control_values.sum()), int((~control_values).sum())],
            ]
            odds_ratio, p_value = fisher_exact(table, alternative=alternative)
            corrected_or = ((table[0][0] + 0.5) * (table[1][1] + 0.5)) / (
                (table[0][1] + 0.5) * (table[1][0] + 0.5)
            )
            rows.append(
                {
                    "comparison": comparison_name,
                    "motif_id": motif_id,
                    "target_groups": ", ".join(map(str, target_groups)),
                    "control_groups": ", ".join(map(str, control_groups)),
                    "target_positive": table[0][0],
                    "target_total": len(target_values),
                    "target_fraction": float(target_values.mean()),
                    "control_positive": table[1][0],
                    "control_total": len(control_values),
                    "control_fraction": float(control_values.mean()),
                    "odds_ratio": float(odds_ratio),
                    "log2_odds_ratio_corrected": float(np.log2(corrected_or)),
                    "p_value": float(p_value),
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["fdr"] = multipletests(result["p_value"].to_numpy(), method="fdr_bh")[1]
        result["neg_log10_fdr"] = -np.log10(result["fdr"].clip(1e-300, 1.0))
    return result


def run_score_motif_enrichment(
    scores: pd.DataFrame,
    groups: pd.Series,
    comparisons: Sequence[tuple[str, Sequence[str], Sequence[str]]],
    *,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Mann–Whitney tests with rank-biserial effect sizes and global BH FDR."""
    aligned_groups = groups.reindex(scores.index)
    rows = []
    for comparison_name, target_groups, control_groups in comparisons:
        target_mask = aligned_groups.isin(list(target_groups))
        control_mask = aligned_groups.isin(list(control_groups))
        for motif_id in scores.columns:
            target = scores.loc[target_mask, motif_id].dropna().to_numpy(dtype=float)
            control = scores.loc[control_mask, motif_id].dropna().to_numpy(dtype=float)
            if len(target) == 0 or len(control) == 0:
                continue
            test = mannwhitneyu(target, control, alternative=alternative)
            effect = 2.0 * float(test.statistic) / (len(target) * len(control)) - 1.0
            rows.append(
                {
                    "comparison": comparison_name,
                    "motif_id": motif_id,
                    "target_groups": ", ".join(map(str, target_groups)),
                    "control_groups": ", ".join(map(str, control_groups)),
                    "target_n": len(target),
                    "control_n": len(control),
                    "target_median_score": float(np.median(target)),
                    "control_median_score": float(np.median(control)),
                    "rank_biserial_effect": effect,
                    "p_value": float(test.pvalue),
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["fdr"] = multipletests(result["p_value"].to_numpy(), method="fdr_bh")[1]
        result["neg_log10_fdr"] = -np.log10(result["fdr"].clip(1e-300, 1.0))
    return result


def motif_fraction_matrix(binary: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    aligned = groups.reindex(binary.index).fillna("Unassigned").astype(str)
    return binary.groupby(aligned).mean()


def generate_gc_length_matched_background(
    targets: Sequence[Region],
    fasta_path: str,
    *,
    ratio: int = 3,
    gc_tolerance: float = 0.05,
    random_seed: int = 42,
    max_attempts: int = 100,
    excluded: Sequence[Region] | None = None,
) -> tuple[list[Region], pd.DataFrame]:
    """Generate reproducible same-length, approximately GC-matched intervals."""
    if ratio < 1 or ratio > 10:
        raise MotifAnalysisError("Background ratio must be between 1 and 10.")
    rng = np.random.default_rng(random_seed)
    backgrounds: list[Region] = []
    quality_rows = []
    with _open_fasta(fasta_path) as fasta:
        references = set(fasta.references)
        lengths = dict(zip(fasta.references, fasta.lengths))
        excluded_by_chrom: dict[str, list[tuple[int, int]]] = {}
        for region in [*targets, *(excluded or [])]:
            resolved = _resolve_chromosome(region.chrom, references)
            if resolved is not None:
                excluded_by_chrom.setdefault(resolved, []).append((region.start, region.end))
        usable = [name for name in fasta.references if lengths[name] > 1000 and "_" not in name]
        weights = np.array([lengths[name] for name in usable], dtype=float)
        weights /= weights.sum()

        for target in targets:
            target_chrom = _resolve_chromosome(target.chrom, references)
            if target_chrom is None or target.end > lengths[target_chrom]:
                continue
            target_seq = fasta.fetch(target_chrom, target.start, target.end).upper()
            target_gc = (target_seq.count("G") + target_seq.count("C")) / max(len(target_seq), 1)
            for replicate in range(ratio):
                best = None
                for _ in range(max_attempts):
                    chrom = str(rng.choice(usable, p=weights))
                    if lengths[chrom] <= target.length:
                        continue
                    start = int(rng.integers(0, lengths[chrom] - target.length))
                    end = start + target.length
                    overlaps = any(start < old_end and end > old_start for old_start, old_end in excluded_by_chrom.get(chrom, []))
                    if overlaps:
                        continue
                    sequence = fasta.fetch(chrom, start, end).upper()
                    if not sequence or sequence.count("N") / len(sequence) > 0.1:
                        continue
                    gc = (sequence.count("G") + sequence.count("C")) / len(sequence)
                    candidate = (abs(gc - target_gc), chrom, start, end, gc)
                    if best is None or candidate[0] < best[0]:
                        best = candidate
                    if candidate[0] <= gc_tolerance:
                        break
                if best is None:
                    continue
                difference, chrom, start, end, gc = best
                region_id = f"bg:{target.region_id}:{replicate + 1}"
                backgrounds.append(Region(region_id, chrom, start, end))
                excluded_by_chrom.setdefault(chrom, []).append((start, end))
                quality_rows.append(
                    {
                        "background_id": region_id,
                        "target_id": target.region_id,
                        "length": target.length,
                        "target_gc": target_gc,
                        "background_gc": gc,
                        "absolute_gc_difference": difference,
                    }
                )
    return backgrounds, pd.DataFrame(quality_rows)


def parse_variants(content: bytes, filename: str) -> pd.DataFrame:
    """Parse VCF (1-based POS) or BED-like TSV (0-based POS) SNVs."""
    if not content:
        raise MotifAnalysisError("The variant input is empty.")
    text = content.decode("utf-8")
    rows = []
    is_vcf = filename.lower().endswith((".vcf", ".vcf.gz")) or any(line.startswith("#CHROM") for line in text.splitlines())
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        try:
            if is_vcf:
                if len(fields) < 5:
                    raise MotifAnalysisError(f"VCF line {line_number} requires CHROM, POS, ID, REF and ALT.")
                chrom, pos_text, variant_name, ref, alt_text = fields[:5]
                pos0 = int(pos_text) - 1
            else:
                if len(fields) < 4:
                    raise MotifAnalysisError(f"TSV line {line_number} requires chromosome, 0-based position, REF and ALT.")
                chrom, pos_text, ref, alt_text = fields[:4]
                variant_name = fields[4] if len(fields) > 4 else "."
                pos0 = int(pos_text)
        except ValueError as exc:
            raise MotifAnalysisError(f"Variant line {line_number} has a non-integer position.") from exc
        for alt in alt_text.split(","):
            ref, alt = ref.upper(), alt.upper()
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            identifier = variant_name if variant_name not in ("", ".") else f"{chrom}:{pos0 + 1}:{ref}>{alt}"
            rows.append(
                {
                    "variant_id": identifier if len(alt_text.split(",")) == 1 else f"{identifier}:{alt}",
                    "chrom": chrom,
                    "position_0based": pos0,
                    "position_1based": pos0 + 1,
                    "ref": ref,
                    "alt": alt,
                    "source_format": "VCF" if is_vcf else "TSV",
                }
            )
    if not rows:
        raise MotifAnalysisError("No supported SNVs were found. The current implementation accepts A/C/G/T substitutions.")
    return pd.DataFrame(rows)


def score_variants(
    variants: pd.DataFrame,
    motif_ids: Sequence[str],
    fasta_path: str,
    *,
    motif_file: str = str(DEFAULT_MOTIF_FILE),
    flank: int = 30,
    fpr: float = 0.01,
    gc_matched: bool = True,
    background_n: int = 5000,
    random_seed: int = 42,
    ncpus: int = 1,
    substantial_delta: float = 0.10,
    threshold_fraction: float | None = None,
) -> VariantMotifResult:
    """Score motif windows overlapping each altered nucleotide on both strands."""
    if not (1 <= len(motif_ids) <= 10):
        raise MotifAnalysisError("Select between 1 and 10 motifs.")
    motifs = _load_selected_motifs(motif_ids, motif_file)
    motif_lookup = {motif.id: motif for motif in motifs}
    scanner = _prepare_scanner(
        motifs,
        fasta_path,
        2 * int(flank) + 1,
        fpr=fpr,
        gc_matched=gc_matched,
        background_n=background_n,
        random_seed=random_seed,
        ncpus=ncpus,
        threshold_fraction=threshold_fraction,
    )
    _import_gimmemotifs()
    from gimmemotifs.c_metrics import pwmscan

    invalid = []
    variant_windows = []
    with _open_fasta(fasta_path) as fasta:
        references = set(fasta.references)
        lengths = dict(zip(fasta.references, fasta.lengths))
        for variant in variants.itertuples(index=False):
            chrom = _resolve_chromosome(str(variant.chrom), references)
            pos0 = int(variant.position_0based)
            if chrom is None or pos0 < 0 or pos0 >= lengths[chrom]:
                invalid.append(f"{variant.variant_id}: coordinate outside reference")
                continue
            reference_base = fasta.fetch(chrom, pos0, pos0 + 1).upper()
            if reference_base != str(variant.ref).upper():
                invalid.append(f"{variant.variant_id}: expected REF {reference_base}, received {variant.ref}")
                continue
            window_start = max(0, pos0 - int(flank))
            window_end = min(lengths[chrom], pos0 + int(flank) + 1)
            ref_sequence = fasta.fetch(chrom, window_start, window_end).upper()
            variant_offset = pos0 - window_start
            alt_sequence = ref_sequence[:variant_offset] + str(variant.alt).upper() + ref_sequence[variant_offset + 1 :]

            variant_windows.append(
                (variant, window_start, variant_offset, ref_sequence, alt_sequence)
            )

    if not variant_windows:
        raise MotifAnalysisError("No variants passed coordinate and reference-allele validation.")
    calibration_sequences = [
        sequence
        for _, _, _, ref_sequence, alt_sequence in variant_windows
        for sequence in (ref_sequence, alt_sequence)
    ]
    effective_thresholds = _calibrated_thresholds(scanner, calibration_sequences, random_seed)
    score_rows = []
    for variant, window_start, variant_offset, ref_sequence, alt_sequence in variant_windows:
        for motif_id in motif_ids:
            motif = motif_lookup[motif_id]
            max_report = max(1, 2 * max(len(ref_sequence) - len(motif) + 1, 1))

            def best_overlapping(sequence: str):
                if len(sequence) < len(motif):
                    return None
                matches = pwmscan(
                    sequence,
                    motif.logodds.tolist(),
                    motif.min_score,
                    max_report,
                    True,
                )
                overlapping = [
                    match for match in matches
                    if int(match[1]) <= variant_offset < int(match[1]) + len(motif)
                ]
                return max(overlapping, key=lambda item: float(item[0])) if overlapping else None

            ref_match = best_overlapping(ref_sequence)
            alt_match = best_overlapping(alt_sequence)
            denominator = max(float(motif.max_score - motif.min_score), np.finfo(float).eps)

            def normalize(match):
                return np.nan if match is None else float(np.clip((float(match[0]) - motif.min_score) / denominator, 0, 1))

            ref_score, alt_score = normalize(ref_match), normalize(alt_match)
            threshold = effective_thresholds[motif_id]
            ref_present = bool(ref_match is not None and float(ref_match[0]) >= threshold)
            alt_present = bool(alt_match is not None and float(alt_match[0]) >= threshold)
            delta = alt_score - ref_score if np.isfinite(ref_score) and np.isfinite(alt_score) else np.nan
            if ref_present and not alt_present:
                effect, category = "loss", -1
            elif alt_present and not ref_present:
                effect, category = "gain", 1
            elif ref_present and alt_present:
                if delta >= substantial_delta:
                    effect, category = "strengthening", 2
                elif delta <= -substantial_delta:
                    effect, category = "weakening", -2
                else:
                    effect, category = "present in both", 0
            else:
                effect, category = "absent in both", 3
            score_rows.append(
                {
                    "variant_id": variant.variant_id,
                    "chrom": variant.chrom,
                    "position_1based": variant.position_1based,
                    "ref": variant.ref,
                    "alt": variant.alt,
                    "motif_id": motif_id,
                    "ref_score": ref_score,
                    "alt_score": alt_score,
                    "delta_score": delta,
                    "ref_present": ref_present,
                    "alt_present": alt_present,
                    "effect": effect,
                    "category_code": category,
                    "ref_match_start_0based": window_start + int(ref_match[1]) if ref_match else np.nan,
                    "ref_match_strand": "+" if ref_match and int(ref_match[2]) == 1 else ("-" if ref_match else None),
                    "alt_match_start_0based": window_start + int(alt_match[1]) if alt_match else np.nan,
                    "alt_match_strand": "+" if alt_match and int(alt_match[2]) == 1 else ("-" if alt_match else None),
                    "raw_score_threshold": threshold,
                    "normalized_score_threshold": np.nan if not np.isfinite(threshold) else np.clip(
                        (threshold - motif.min_score) / denominator, 0, 1
                    ),
                }
            )

    scores = pd.DataFrame(score_rows)
    if scores.empty:
        raise MotifAnalysisError("No variants passed coordinate and reference-allele validation.")
    paired_parts = []
    for motif_id in motif_ids:
        motif_scores = scores[scores["motif_id"] == motif_id].set_index("variant_id")
        paired_parts.append(motif_scores[["ref_score", "alt_score"]].rename(columns={
            "ref_score": f"{motif_id} REF",
            "alt_score": f"{motif_id} ALT",
        }))
    paired = pd.concat(paired_parts, axis=1)
    delta = scores.pivot(index="variant_id", columns="motif_id", values="delta_score").reindex(columns=motif_ids)
    categorical = scores.pivot(index="variant_id", columns="motif_id", values="category_code").reindex(columns=motif_ids)
    settings = {
        "backend": "GimmeMotifs",
        "motif_database": MOTIF_DATABASE_NAME,
        "motif_database_version": MOTIF_DATABASE_VERSION,
        "genome_assembly": "hg38",
        "reference_fasta": str(Path(fasta_path).resolve()),
        "fpr": float(fpr),
        "threshold_mode": "normalized fixed threshold" if threshold_fraction is not None else "motif-specific FPR",
        "normalized_threshold": float(threshold_fraction) if threshold_fraction is not None else None,
        "flank": int(flank),
        "substantial_delta": float(substantial_delta),
        "random_seed": int(random_seed),
        "both_strands": True,
        "invalid_variants": invalid,
        "effective_thresholds": _threshold_table(motifs, effective_thresholds, fpr).to_dict("records"),
        "scope": "Only motif windows overlapping the altered nucleotide are scored.",
    }
    return VariantMotifResult(scores, paired, delta, categorical, settings)
