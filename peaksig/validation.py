"""BED validation that does not silently rewrite scientific inputs."""

from __future__ import annotations

from dataclasses import dataclass

from .exceptions import InputValidationError


@dataclass(frozen=True)
class BedValidationReport:
    interval_count: int
    comment_count: int
    duplicate_count: int
    chromosome_count: int
    is_sorted: bool
    has_overlaps: bool


def validate_bed_bytes(
    content: bytes,
    *,
    max_bytes: int = 100 * 1024 * 1024,
    max_intervals: int = 1_000_000,
) -> BedValidationReport:
    """Validate BED's required columns using 0-based, half-open conventions.

    Duplicate, overlapping, and unsorted intervals are reported but retained.
    Invalid coordinates fail with a line-specific message.
    """
    if not content:
        raise InputValidationError("The BED input is empty.")
    if len(content) > max_bytes:
        raise InputValidationError(f"BED input exceeds the {max_bytes:,}-byte limit.")
    if b"\x00" in content:
        raise InputValidationError("BED input contains NUL bytes and is not a text file.")

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputValidationError("BED input must be UTF-8 encoded text.") from exc

    intervals: list[tuple[str, int, int]] = []
    comments = 0
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("track") or line.startswith("browser"):
            comments += 1
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            raise InputValidationError(
                f"BED line {line_number} has {len(fields)} column(s); at least 3 tab-separated columns are required."
            )
        chrom = fields[0].strip()
        if not chrom or any(char.isspace() for char in chrom):
            raise InputValidationError(f"BED line {line_number} has an invalid chromosome name.")
        try:
            start, end = int(fields[1]), int(fields[2])
        except ValueError as exc:
            raise InputValidationError(f"BED line {line_number} start/end must be integers.") from exc
        if start < 0:
            raise InputValidationError(f"BED line {line_number} has a negative start coordinate.")
        if end <= start:
            raise InputValidationError(
                f"BED line {line_number} must satisfy end > start for half-open intervals."
            )
        intervals.append((chrom, start, end))
        if len(intervals) > max_intervals:
            raise InputValidationError(f"BED input exceeds the {max_intervals:,}-interval limit.")

    if not intervals:
        raise InputValidationError("The BED input contains no data intervals.")

    duplicate_count = len(intervals) - len(set(intervals))
    is_sorted = all(left <= right for left, right in zip(intervals, intervals[1:]))
    has_overlaps = False
    last_end: dict[str, int] = {}
    for chrom, start, end in sorted(intervals):
        if start < last_end.get(chrom, -1):
            has_overlaps = True
            break
        last_end[chrom] = max(last_end.get(chrom, -1), end)

    return BedValidationReport(
        interval_count=len(intervals),
        comment_count=comments,
        duplicate_count=duplicate_count,
        chromosome_count=len({item[0] for item in intervals}),
        is_sorted=is_sorted,
        has_overlaps=has_overlaps,
    )
