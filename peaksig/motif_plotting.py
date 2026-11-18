"""Plot preparation for motif matrices, independent of Streamlit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from peaksig.heatmap_display import add_row_group_gaps
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist


def _finite_for_clustering(matrix: pd.DataFrame) -> np.ndarray:
    values = matrix.to_numpy(dtype=float)
    if not values.size:
        return values
    column_medians = np.nanmedian(values, axis=0)
    column_medians = np.where(np.isfinite(column_medians), column_medians, 0.0)
    missing_rows, missing_cols = np.where(~np.isfinite(values))
    values[missing_rows, missing_cols] = column_medians[missing_cols]
    return values


def clustered_order(matrix: pd.DataFrame, axis: int = 0) -> list:
    """Return stable hierarchical-clustering labels, tolerating missing values."""
    working = matrix if axis == 0 else matrix.T
    if len(working) < 2:
        return list(working.index)
    values = _finite_for_clustering(working)
    distances = pdist(values, metric="euclidean")
    if not distances.size or not np.isfinite(distances).all() or np.allclose(distances, 0):
        return list(working.index)
    order = leaves_list(linkage(distances, method="average", optimal_ordering=True))
    return list(working.index[order])


def order_motif_matrix(
    matrix: pd.DataFrame,
    *,
    cluster_rows: bool = False,
    cluster_columns: bool = False,
    row_groups: pd.Series | None = None,
    sort_column: str | None = None,
) -> pd.DataFrame:
    """Order a matrix while optionally keeping annotated region groups together."""
    ordered = matrix.copy()
    if row_groups is not None:
        groups = row_groups.reindex(ordered.index).fillna("Unassigned").astype(str)
        parts = []
        for group in pd.unique(groups):
            part = ordered.loc[groups[groups == group].index]
            if cluster_rows:
                part = part.loc[clustered_order(part)]
            parts.append(part)
        ordered = pd.concat(parts) if parts else ordered
    elif cluster_rows:
        ordered = ordered.loc[clustered_order(ordered)]
    elif sort_column and sort_column in ordered.columns:
        ordered = ordered.sort_values(sort_column, ascending=False, na_position="last")

    if cluster_columns and ordered.shape[1] > 1:
        ordered = ordered.loc[:, clustered_order(ordered, axis=1)]
    return ordered


def make_motif_heatmap(
    matrix: pd.DataFrame,
    *,
    title: str,
    colorscale="Viridis",
    zmin: float | None = None,
    zmax: float | None = None,
    zmid: float | None = None,
    colorbar_title: str = "Value",
    row_groups: pd.Series | None = None,
    cluster_rows: bool = False,
    cluster_columns: bool = False,
    sort_column: str | None = None,
    height: int | None = None,
) -> tuple[go.Figure, pd.DataFrame]:
    ordered = order_motif_matrix(
        matrix,
        cluster_rows=cluster_rows,
        cluster_columns=cluster_columns,
        row_groups=row_groups,
        sort_column=sort_column,
    )
    heatmap = go.Heatmap(
        z=ordered.to_numpy(dtype=float),
        x=[str(value) for value in ordered.columns],
        y=[str(value) for value in ordered.index],
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
        zmid=zmid,
        colorbar={"title": colorbar_title},
        hovertemplate="Region: %{y}<br>Motif: %{x}<br>Value: %{z:.4g}<extra></extra>",
    )

    if row_groups is not None:
        ordered_groups = row_groups.reindex(ordered.index).fillna("Unassigned").astype(str)
        labels = list(pd.unique(ordered_groups))
        codes = ordered_groups.map({label: index for index, label in enumerate(labels)}).to_numpy()
        palette = [
            "#3B82F6", "#F97316", "#10B981", "#8B5CF6", "#EC4899",
            "#14B8A6", "#EAB308", "#64748B", "#EF4444", "#06B6D4",
        ]
        stops = []
        for index, _ in enumerate(labels):
            lower = index / max(len(labels), 1)
            upper = (index + 1) / max(len(labels), 1)
            color = palette[index % len(palette)]
            stops.extend([(lower, color), (upper, color)])
        figure = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.035, 0.965], horizontal_spacing=0.01)
        figure.add_trace(
            go.Heatmap(
                z=codes[:, None],
                x=["Group"],
                y=[str(value) for value in ordered.index],
                colorscale=stops,
                zmin=0,
                zmax=max(len(labels), 1),
                showscale=False,
                customdata=np.array(ordered_groups)[:, None],
                hovertemplate="Region: %{y}<br>Group: %{customdata}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        figure.add_trace(heatmap, row=1, col=2)
        figure.update_xaxes(showticklabels=False, row=1, col=1)
        add_row_group_gaps(
            figure,
            ordered_groups,
            axis_pairs=((1, 1), (2, 2)),
        )
    else:
        figure = go.Figure(heatmap)

    figure.update_layout(
        title=title,
        height=height or int(np.clip(360 + 5 * len(ordered), 520, 1200)),
        margin={"l": 120, "r": 80, "t": 70, "b": 100},
        font={"size": 14},
    )
    heatmap_column = 2 if row_groups is not None else 1
    figure.update_xaxes(
        side="top",
        tickangle=-45,
        showticklabels=ordered.shape[1] <= 25,
        row=1,
        col=heatmap_column,
    )
    figure.update_yaxes(autorange="reversed")
    return figure, ordered


def make_variant_categorical_heatmap(
    matrix: pd.DataFrame,
    *,
    cluster_rows: bool = False,
    height: int | None = None,
) -> tuple[go.Figure, pd.DataFrame]:
    ordered = order_motif_matrix(matrix, cluster_rows=cluster_rows)
    # -2 weakening, -1 loss, 0 present both, +1 gain, +2 strengthening,
    # +3 absent both. Discrete colors retain score-changing states.
    mapping = {-2: 0, -1: 1, 0: 2, 1: 3, 2: 4, 3: 5}
    display = ordered.replace(mapping)
    colors = ["#1E3A8A", "#60A5FA", "#9CA3AF", "#F87171", "#991B1B", "#F8FAFC"]
    stops = []
    for index, color in enumerate(colors):
        lower = max(0.0, (index - 0.5) / 5)
        upper = min(1.0, (index + 0.5) / 5)
        stops.extend([(lower, color), (upper, color)])
    figure, _ = make_motif_heatmap(
        display,
        title="Variant-dependent motif effects",
        colorscale=stops,
        zmin=0,
        zmax=5,
        colorbar_title="Effect",
        height=height,
    )
    figure.data[-1].colorbar.update(
        tickmode="array",
        tickvals=list(range(6)),
        ticktext=["Weakening", "Loss", "Both", "Gain", "Strengthening", "Absent"],
    )
    return figure, ordered


def make_enrichment_bar(results: pd.DataFrame, *, continuous: bool = False) -> go.Figure:
    value = "rank_biserial_effect" if continuous else "log2_odds_ratio_corrected"
    label = "Rank-biserial effect" if continuous else "Corrected log2 odds ratio"
    plotted = results.copy()
    plotted["label"] = plotted["comparison"].astype(str) + " · " + plotted["motif_id"].astype(str)
    plotted = plotted.sort_values(value)
    colors = np.where(plotted[value] >= 0, "#E85D4A", "#4776D0")
    figure = go.Figure(go.Bar(
        x=plotted[value],
        y=plotted["label"],
        orientation="h",
        marker_color=colors,
        customdata=np.column_stack([plotted["fdr"], plotted["p_value"]]),
        hovertemplate=f"%{{y}}<br>{label}: %{{x:.3f}}<br>FDR: %{{customdata[0]:.3g}}<br>p: %{{customdata[1]:.3g}}<extra></extra>",
    ))
    figure.add_vline(x=0, line_color="#475569", line_width=1)
    figure.update_layout(height=max(460, 30 * len(plotted)), xaxis_title=label, yaxis_title="", font={"size": 14})
    return figure
