"""Deterministic, display-only subsetting for large PeakSig heatmaps."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def _sample_columns(
    columns: list[str],
    groups: pd.Series,
    limit: int,
    strategy: str,
    seed: int,
) -> list[str]:
    if len(columns) <= limit:
        return columns

    rng = np.random.default_rng(seed)
    group_values = groups.reindex(columns).fillna("Unannotated").astype(str)
    grouped = {name: group_values[group_values == name].index.tolist() for name in group_values.unique()}
    allocations = {name: 0 for name in grouped}

    if strategy == "Balance groups equally":
        remaining = limit
        active = list(grouped)
        while remaining and active:
            progressed = False
            for name in list(active):
                if allocations[name] < len(grouped[name]) and remaining:
                    allocations[name] += 1
                    remaining -= 1
                    progressed = True
                if allocations[name] >= len(grouped[name]):
                    active.remove(name)
            if not progressed:
                break
    else:
        exact = {name: limit * len(vals) / len(columns) for name, vals in grouped.items()}
        allocations = {name: min(len(grouped[name]), int(np.floor(value))) for name, value in exact.items()}
        remaining = limit - sum(allocations.values())
        priority = sorted(grouped, key=lambda name: (exact[name] - allocations[name], len(grouped[name])), reverse=True)
        while remaining:
            progressed = False
            for name in priority:
                if allocations[name] < len(grouped[name]) and remaining:
                    allocations[name] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    chosen = set()
    for name, values in grouped.items():
        count = allocations[name]
        if count:
            chosen.update(rng.choice(values, size=count, replace=False).tolist())
    return [column for column in columns if column in chosen]


def sample_heatmap_columns(
    columns, groups: pd.Series, max_columns: int, strategy: str, *, row_count: int,
    max_cells: int | None = None, seed: int = 42,
) -> list[str]:
    """Sample plotted columns before making a copy of the selected matrix."""
    limit = max(1, int(max_columns))
    if max_cells is not None and row_count:
        limit = min(limit, max(1, int(max_cells) // row_count))
    return _sample_columns(list(columns), groups, limit, strategy, seed)


def select_cluster_display_loci(
    matrix: pd.DataFrame,
    fitted_loci: pd.Index,
    fitted_groups: np.ndarray,
    eligible_overlaps: pd.Series,
    *,
    min_overlaps: int,
    limit: int,
    predict_groups: Callable[[np.ndarray], np.ndarray] | None = None,
    batch_cells: int = 2_000_000,
) -> tuple[pd.Index, np.ndarray, int]:
    """Retain the fitted groups and optionally classify additional display rows."""
    counts = eligible_overlaps.reindex(fitted_loci).fillna(-1).to_numpy(dtype=np.int64)
    keep = np.flatnonzero(counts >= min_overlaps)
    if len(keep) > limit:
        keep = np.sort(keep[np.argsort(-counts[keep], kind="stable")[:limit]])
    loci = fitted_loci[keep]
    groups = fitted_groups[keep]
    extra_count = 0

    if predict_groups is not None and len(loci) < limit:
        candidates = eligible_overlaps[
            (eligible_overlaps >= min_overlaps) & ~eligible_overlaps.index.isin(fitted_loci)
        ]
        extra_loci = candidates.nlargest(limit - len(loci), keep="first").index
        extra_count = len(extra_loci)
        if extra_count:
            batch_rows = max(1, batch_cells // max(1, matrix.shape[1]))
            extra_groups = [
                predict_groups(matrix.loc[extra_loci[start:start + batch_rows]].to_numpy(dtype=float))
                for start in range(0, extra_count, batch_rows)
            ]
            combined = loci.append(extra_loci)
            combined_groups = np.concatenate((groups, *extra_groups))
            order = np.argsort(np.where(combined_groups == 0, np.inf, combined_groups), kind="stable")
            return combined[order], combined_groups[order], extra_count
    return loci, groups, extra_count


def binary_overlap_counts(matrix: pd.DataFrame, columns, *, batch_cells: int = 8_000_000) -> pd.Series:
    """Count binary overlaps without allocating a second full-width matrix."""
    positions = matrix.columns.get_indexer(columns)
    if np.any(positions < 0):
        raise ValueError("Selected heatmap tracks are not in the analysis matrix")
    if len(positions) == len(matrix.columns):
        return matrix.sum(axis=1)
    batch_rows = max(1, batch_cells // max(1, len(positions)))
    output = np.empty(len(matrix), dtype=np.int64)
    for start in range(0, len(matrix), batch_rows):
        stop = min(start + batch_rows, len(matrix))
        output[start:stop] = matrix.iloc[start:stop, positions].sum(axis=1).to_numpy(dtype=np.int64)
    return pd.Series(output, index=matrix.index)


def subset_heatmap_matrix(
    matrix: pd.DataFrame,
    column_groups: pd.Series,
    min_row_overlaps: int = 5,
    max_rows: int = 20000,
    max_columns: int = 10000,
    column_strategy: str = "Preserve group ratios",
    seed: int = 42,
    row_groups: Sequence[object] | None = None,
    max_cells: int | None = None,
    row_counts: pd.Series | None = None,
    ordered_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Return a plot-sized matrix without modifying the analysis matrix.

    Rows below ``min_row_overlaps`` are removed. If the remaining row count is
    above ``max_rows``, loci with the most overlaps are retained while their
    existing visual order is preserved. When ``row_groups`` are supplied, the
    row limit is allocated proportionally across those groups so a large class
    cannot remove smaller classes from the displayed heatmap. Columns are
    sampled deterministically, either proportionally to their metadata groups
    or as evenly as possible.
    """
    if matrix.empty:
        return matrix.copy(), np.array([], dtype=int), []

    if row_counts is None:
        input_matrix = matrix if ordered_columns is None else matrix.loc[:, list(ordered_columns)]
        row_counts = (input_matrix > 0).sum(axis=1)
    display_columns = matrix.columns if ordered_columns is None else ordered_columns
    eligible_positions = np.flatnonzero(row_counts.to_numpy() >= max(0, int(min_row_overlaps)))
    if len(eligible_positions) > max_rows:
        if row_groups is None:
            eligible_counts = row_counts.iloc[eligible_positions].to_numpy(dtype=np.int64)
            ranked = np.argsort(-eligible_counts, kind="stable")[:max_rows]
            eligible_positions = np.sort(eligible_positions[ranked])
        else:
            row_group_values = np.asarray(list(row_groups), dtype=object)
            if len(row_group_values) != len(row_counts):
                raise ValueError("row_groups must contain one value per ordered row")

            eligible_groups = row_group_values[eligible_positions]
            ordered_groups = list(dict.fromkeys(eligible_groups.tolist()))
            group_positions = {
                group: eligible_positions[eligible_groups == group]
                for group in ordered_groups
            }
            group_sizes = {group: len(positions) for group, positions in group_positions.items()}
            exact_allocations = {
                group: max_rows * size / len(eligible_positions)
                for group, size in group_sizes.items()
            }
            allocations = {
                group: min(size, max(1, int(np.floor(exact_allocations[group]))))
                for group, size in group_sizes.items()
            }

            while sum(allocations.values()) > max_rows:
                reducible = [group for group in ordered_groups if allocations[group] > 1]
                if not reducible:
                    break
                group = max(
                    reducible,
                    key=lambda item: allocations[item] - exact_allocations[item],
                )
                allocations[group] -= 1

            while sum(allocations.values()) < max_rows:
                expandable = [
                    group for group in ordered_groups
                    if allocations[group] < group_sizes[group]
                ]
                if not expandable:
                    break
                group = max(
                    expandable,
                    key=lambda item: exact_allocations[item] - allocations[item],
                )
                allocations[group] += 1

            selected_positions = []
            for group in ordered_groups:
                positions = group_positions[group]
                group_counts = row_counts.iloc[positions].to_numpy(dtype=np.int64)
                ranked = np.argsort(-group_counts, kind="stable")[:allocations[group]]
                selected_positions.extend(positions[ranked].tolist())
            eligible_positions = np.sort(np.asarray(selected_positions, dtype=int))

    sampled_columns = sample_heatmap_columns(
        display_columns, column_groups, max_columns, column_strategy,
        row_count=len(eligible_positions), max_cells=max_cells, seed=seed,
    )
    matrix_rows = eligible_positions
    if not row_counts.index.equals(matrix.index):
        matrix_rows = matrix.index.get_indexer(row_counts.index[eligible_positions])
        if np.any(matrix_rows < 0):
            raise ValueError("Selected heatmap loci are not in the analysis matrix")
    return matrix.iloc[matrix_rows, matrix.columns.get_indexer(sampled_columns)], eligible_positions, sampled_columns
