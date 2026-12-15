"""Normalize variant-oriented query inputs into hg38 BED records."""

from __future__ import annotations

import gzip
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import pyarrow.compute as pc
import pyarrow.dataset as ds

from peaksig.validation import normalize_bed_chromosome_prefix, validate_bed_bytes


class VariantInputError(ValueError):
    """Raised when a query input cannot be converted into valid hg38 intervals."""


@dataclass(frozen=True)
class NormalizedQuery:
    bed_bytes: bytes
    records: tuple[dict[str, object], ...]
    source_format: str
    warning: str | None = None


def _normalise_chromosome(value: str) -> str:
    chromosome = str(value).strip()
    if not chromosome:
        raise VariantInputError("A variant record has an empty chromosome value.")
    if chromosome.lower().startswith("chr"):
        chromosome = chromosome[3:]
    if chromosome.upper() in {"M", "MT"}:
        chromosome = "M"
    return f"chr{chromosome}"


def _decode_upload(file_name: str, content: bytes) -> str:
    try:
        payload = gzip.decompress(content) if file_name.lower().endswith(".gz") else content
        return payload.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise VariantInputError(f"Could not read {file_name} as a UTF-8 text file.") from exc


def _bed_bytes(records: Iterable[dict[str, object]]) -> bytes:
    lines = [
        f"{record['chrom']}\t{int(record['start'])}\t{int(record['end'])}\t{record['name']}"
        for record in records
    ]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def _is_bed_data_line(line: bytes) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith((b"#", b"track", b"browser"))


def limit_query_loci(
    query: NormalizedQuery,
    max_loci: int,
    *,
    seed: int | None = None,
) -> tuple[NormalizedQuery, int]:
    """Keep up to max_loci input rows, sampling only when a seed is supplied."""
    if query.records:
        original_count = len(query.records)
    else:
        bed_lines = query.bed_bytes.splitlines(keepends=True)
        data_indices = [index for index, line in enumerate(bed_lines) if _is_bed_data_line(line)]
        original_count = len(data_indices)

    if original_count <= max_loci:
        return query, original_count
    if seed is None:
        raise VariantInputError(
            f"The query contains {original_count:,} interval rows. Epigenetic Context allows "
            f"up to {max_loci:,} per run. Enable “Subsample larger inputs” under “Large inputs” "
            "and run again, or provide a smaller query."
        )

    selected = sorted(random.Random(seed).sample(range(original_count), max_loci))
    if query.records:
        records = tuple(query.records[index] for index in selected)
        return replace(query, bed_bytes=_bed_bytes(records), records=records), original_count

    # Validate the original BED so sampling cannot hide a malformed input row.
    validate_bed_bytes(
        query.bed_bytes, max_bytes=len(query.bed_bytes), max_intervals=original_count
    )
    kept_indices = {data_indices[index] for index in selected}
    sampled_bed = b"".join(
        line for index, line in enumerate(bed_lines)
        if index in kept_indices or not _is_bed_data_line(line)
    )
    return replace(query, bed_bytes=sampled_bed), original_count


def parse_rsid_text(text: str) -> tuple[int, ...]:
    """Extract unique numeric rsIDs from pasted, CSV, TSV, or whitespace text."""
    identifiers: list[int] = []
    seen: set[int] = set()
    for token in re.split(r"[\s,;]+", text):
        cleaned = token.strip().strip('"\'').lower()
        match = re.fullmatch(r"(?:rs)?(\d+)", cleaned)
        if not match:
            continue
        numeric_id = int(match.group(1))
        if numeric_id not in seen:
            seen.add(numeric_id)
            identifiers.append(numeric_id)
    if not identifiers:
        raise VariantInputError(
            "No valid dbSNP identifiers were found. Use values such as rs775809821, "
            "separated by new lines, spaces, commas, or semicolons."
        )
    return tuple(identifiers)


def rsids_to_bed(
    text: str,
    parquet_path: str | Path,
    *,
    upstream_bp: int = 25,
    downstream_bp: int = 25,
) -> NormalizedQuery:
    """Resolve dbSNP identifiers and expand their hg38 BED intervals."""
    if upstream_bp < 0 or downstream_bp < 0:
        raise VariantInputError("rsID coordinate expansion values cannot be negative.")
    identifiers = parse_rsid_text(text)
    lookup_path = Path(parquet_path)
    if not lookup_path.is_file():
        raise VariantInputError("The bundled dbSNP coordinate lookup is unavailable.")

    try:
        dataset = ds.dataset(lookup_path, format="parquet")
        table = dataset.to_table(
            columns=["rsid", "chr", "start", "end"],
            filter=pc.field("rsid").isin(list(identifiers)),
        )
    except Exception as exc:
        raise VariantInputError(f"Could not query the dbSNP coordinate lookup: {exc}") from exc

    matches: dict[int, list[tuple[str, int, int]]] = {}
    for numeric_id, chrom, start, end in zip(
        table["rsid"].to_pylist(),
        table["chr"].to_pylist(),
        table["start"].to_pylist(),
        table["end"].to_pylist(),
    ):
        matches.setdefault(int(numeric_id), []).append((str(chrom), int(start), int(end)))

    records: list[dict[str, object]] = []
    missing: list[str] = []
    for numeric_id in identifiers:
        resolved = matches.get(numeric_id, [])
        if not resolved:
            missing.append(f"rs{numeric_id}")
            continue
        for chrom, original_start, original_end in resolved:
            records.append(
                {
                    "chrom": _normalise_chromosome(chrom),
                    "start": max(0, original_start - int(upstream_bp)),
                    "end": original_end + int(downstream_bp),
                    "name": f"rs{numeric_id}",
                    "original_start": original_start,
                    "original_end": original_end,
                    "upstream_bp": int(upstream_bp),
                    "downstream_bp": int(downstream_bp),
                }
            )

    if not records:
        raise VariantInputError(
            "None of the supplied dbSNP identifiers were found in the bundled hg38 lookup."
        )

    # Distinct rsIDs can resolve to the same hg38 interval (for example when
    # dbSNP retains aliases for one variant). PeakSig's matrix output names
    # rows by genomic coordinate, so keeping both records would create a
    # duplicate DataFrame index and later make pandas reindexing fail. Collapse
    # coordinate-identical mappings while retaining every rsID as an alias.
    records_by_coordinate: dict[tuple[str, int, int], dict[str, object]] = {}
    collapsed_coordinate_mappings = 0
    for record in records:
        coordinate = (
            str(record["chrom"]),
            int(record["start"]),
            int(record["end"]),
        )
        existing = records_by_coordinate.get(coordinate)
        if existing is None:
            records_by_coordinate[coordinate] = record.copy()
            continue
        existing_names = str(existing["name"]).split(";")
        incoming_name = str(record["name"])
        if incoming_name not in existing_names:
            existing["name"] = ";".join([*existing_names, incoming_name])
        collapsed_coordinate_mappings += 1
    records = list(records_by_coordinate.values())

    warning_parts: list[str] = []
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f" and {len(missing) - 10:,} more"
        warning_parts.append(
            f"{len(missing):,} of {len(identifiers):,} unique rsIDs were not found in the "
            f"dbSNP build: {preview}{suffix}."
        )
    if collapsed_coordinate_mappings:
        warning_parts.append(
            f"Collapsed {collapsed_coordinate_mappings:,} coordinate-identical dbSNP "
            "mapping(s); all corresponding rsIDs are retained as aliases."
        )
    warning = " ".join(warning_parts) or None
    return NormalizedQuery(
        bed_bytes=_bed_bytes(records),
        records=tuple(records),
        source_format="dbSNP rsIDs",
        warning=warning,
    )


def vcf_to_bed(file_name: str, content: bytes) -> NormalizedQuery:
    """Convert VCF records to BED intervals using the 1-based VCF POS and REF span."""
    text = _decode_upload(file_name, content)
    reference_headers: list[str] = []
    records: list[dict[str, object]] = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("##reference="):
            reference_headers.append(line.split("=", 1)[1].strip())
            continue
        if line.startswith("#"):
            continue

        fields = raw_line.split("\t")
        if len(fields) < 5:
            fields = raw_line.split()
        if len(fields) < 5:
            raise VariantInputError(
                f"VCF line {line_number} requires CHROM, POS, ID, REF, and ALT columns."
            )

        chrom_raw, pos_raw, variant_id, ref, alt = fields[:5]
        try:
            pos_1_based = int(pos_raw)
        except ValueError as exc:
            raise VariantInputError(f"VCF line {line_number} has a non-integer POS value.") from exc
        if pos_1_based < 1:
            raise VariantInputError(f"VCF line {line_number} has POS < 1.")

        chrom = _normalise_chromosome(chrom_raw)
        start = pos_1_based - 1
        ref_span = max(1, len(ref))
        if alt.startswith("<") and len(fields) > 7:
            end_match = re.search(r"(?:^|;)END=(\d+)(?:;|$)", fields[7])
            end = int(end_match.group(1)) if end_match else start + ref_span
        else:
            end = start + ref_span
        if end <= start:
            end = start + 1

        name = variant_id if variant_id not in {"", "."} else f"{chrom}:{pos_1_based}:{ref}>{alt}"
        records.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "name": name,
                "ref": ref,
                "alt": alt,
                "filter": fields[6] if len(fields) > 6 else ".",
            }
        )

    if not records:
        raise VariantInputError("The VCF contains no variant records.")

    reference_text = " ".join(reference_headers).lower()
    if any(marker in reference_text for marker in ("grch37", "hg19")):
        raise VariantInputError("The VCF header identifies GRCh37/hg19; hg38 coordinates are required.")
    warning = None
    if not reference_headers:
        warning = "The VCF does not declare its reference assembly. PeakSig assumes that its coordinates are hg38."

    return NormalizedQuery(
        bed_bytes=_bed_bytes(records),
        records=tuple(records),
        source_format="VCF",
        warning=warning,
    )


def normalize_uploaded_query(file_name: str, content: bytes) -> NormalizedQuery:
    """Return BED bytes for a BED-like or VCF upload."""
    lower_name = file_name.lower()
    if lower_name.endswith((".vcf", ".vcf.gz")):
        return vcf_to_bed(file_name, content)
    if lower_name.endswith(".gz"):
        raise VariantInputError("Only gzip-compressed VCF files are accepted; upload BED-like files uncompressed.")
    if not content.strip():
        raise VariantInputError("The uploaded coordinate file is empty.")
    normalized_content, changed_count = normalize_bed_chromosome_prefix(content)
    warning = None
    if changed_count:
        warning = (
            f"PeakSig added the 'chr' prefix to {changed_count:,} chromosome value(s) "
            "before analysis."
        )
    return NormalizedQuery(
        bed_bytes=normalized_content,
        records=tuple(),
        source_format="BED-like",
        warning=warning,
    )
