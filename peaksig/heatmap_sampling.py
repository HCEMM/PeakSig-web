"""Deterministic, display-only subsetting for large PeakSig heatmaps."""

from __future__ import annotations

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


def subset_heatmap_matrix(
    matrix: pd.DataFrame,
    column_groups: pd.Series,
    min_row_overlaps: int = 5,
    max_rows: int = 20000,
    max_columns: int = 10000,
    column_strategy: str = "Preserve group ratios",
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Return a plot-sized matrix without modifying the analysis matrix.

    Rows below ``min_row_overlaps`` are removed. If the remaining row count is
    above ``max_rows``, loci with the most overlaps are retained while their
    existing visual order is preserved. Columns are sampled deterministically,
    either proportionally to their metadata groups or as evenly as possible.
    """
    if matrix.empty:
        return matrix.copy(), np.array([], dtype=int), []

    row_counts = (matrix > 0).sum(axis=1)
    eligible_positions = np.flatnonzero(row_counts.to_numpy() >= max(0, int(min_row_overlaps)))
    if len(eligible_positions) > max_rows:
        eligible_counts = row_counts.iloc[eligible_positions].to_numpy()
        ranked = np.argsort(-eligible_counts, kind="stable")[:max_rows]
        eligible_positions = np.sort(eligible_positions[ranked])

    row_subset = matrix.iloc[eligible_positions]
    sampled_columns = _sample_columns(
        list(row_subset.columns), column_groups, max(1, int(max_columns)), column_strategy, seed
    )
    return row_subset.loc[:, sampled_columns], eligible_positions, sampled_columns
