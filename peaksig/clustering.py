"""Clustering helpers shared by PeakSig workflows."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist


def finite_correlation_sample_order(values) -> tuple[list[int], list[int]]:
    """Order sample columns by correlation without failing on constant columns.

    Correlation distance is undefined for a column with fewer than two finite
    observations or zero variance. Such columns are retained in their original
    relative order after the clustered, informative columns.

    Returns
    -------
    order
        Column indices in display order.
    unclustered
        Column indices excluded from correlation clustering.
    """

    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Sample ordering expects a two-dimensional matrix.")

    sample_count = matrix.shape[1]
    if sample_count <= 1:
        return list(range(sample_count)), []

    cleaned = matrix.copy()
    informative: list[int] = []
    unclustered: list[int] = []

    for sample_index in range(sample_count):
        column = cleaned[:, sample_index]
        finite = np.isfinite(column)
        finite_values = column[finite]

        if finite_values.size < 2 or np.ptp(finite_values) == 0:
            unclustered.append(sample_index)
            continue

        # Missing values should not make an otherwise informative sample
        # impossible to order. Median imputation is used only for calculating
        # the display dendrogram and does not modify the plotted matrix.
        if not finite.all():
            column[~finite] = np.median(finite_values)
        informative.append(sample_index)

    clustered_order = informative.copy()
    if len(informative) >= 2:
        distances = pdist(cleaned[:, informative].T, metric="correlation")
        if distances.size and np.isfinite(distances).all():
            links = linkage(distances, method="average")
            local_order = dendrogram(links, no_plot=True)["leaves"]
            clustered_order = [informative[index] for index in local_order]
        else:
            # Numerical edge cases should never prevent heatmap generation.
            unclustered = informative + unclustered
            clustered_order = []

    return clustered_order + unclustered, unclustered
