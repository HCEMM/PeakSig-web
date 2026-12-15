"""Focused locus-by-factor co-localization for Reference Enrichment results."""

from __future__ import annotations

import io
import logging
from typing import Mapping
import zipfile

import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plotly.subplots import make_subplots
from peaksig.heatmap_display import add_row_group_gaps, top_annotation_colors
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
import streamlit as st

from config import db_config
from peaksig.colocalization_scope import (
    GROUP_ONE_FACTOR,
    MATCH_ENRICHMENT_FILTER,
    aggregate_matrix_by_annotation,
    apply_factor_annotation_scope,
    clean_track_name,
    prepare_grouped_factor_matrix,
    render_factor_annotation_scope,
    scope_signature,
)
from peaksig.engine import MatrixMode, PeakSigEngine
from peaksig.heatmap_rendering import (
    STATIC_HEATMAP_CELL_THRESHOLD,
    STATIC_HEATMAP_WARNING,
)
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_shell import render_plotly_figure_downloads


_INVALID_LABELS = {"", "none", "unknown", "nan", "na", "null", "-", "unannotated"}
COLOCALIZATION_COLUMN_LABEL_FONT_SIZE = 16
CLUSTER_LEGEND_FONT_SIZE = 14
REFERENCE_COLOC_STATIC_ROW_THRESHOLD = 15_000
REFERENCE_COLOC_DTC_FIT_LIMIT = 5_000
_LOG = logging.getLogger(__name__)


def _cluster_bed_archive(matrix: pd.DataFrame, labels: np.ndarray) -> bytes:
    """Return one BED file per co-localization cluster in a ZIP archive."""
    archive_buffer = io.BytesIO()
    label_values = np.asarray(labels, dtype=int)
    with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for cluster_id in sorted(np.unique(label_values)):
            lines: list[str] = []
            for coordinate in matrix.index[label_values == cluster_id].astype(str):
                try:
                    chrom, interval = coordinate.split(":", 1)
                    start, end = interval.rsplit("-", 1)
                    int(start)
                    int(end)
                except (TypeError, ValueError):
                    continue
                if not chrom.startswith("chr"):
                    chrom = f"chr{chrom}"
                lines.append(f"{chrom}\t{start}\t{end}\n")
            archive.writestr(f"cluster_{cluster_id}_loci.bed", "".join(lines))
    return archive_buffer.getvalue()


def _clean_track_name(value: object) -> str:
    return clean_track_name(value)


def _rank_factor_labels(
    enrichment_results: pd.DataFrame,
    metric_column: str,
) -> tuple[list[str], str | None]:
    """Return median-ranked biological labels, falling back to track names."""
    if enrichment_results is None or enrichment_results.empty:
        return [], None

    label_column = None
    for candidate in ("Factor", "factor", "TF", "feature", "name", "track_name"):
        if candidate not in enrichment_results.columns:
            continue
        labels = enrichment_results[candidate].astype("string").str.strip()
        if (~labels.str.lower().isin(_INVALID_LABELS)).any():
            label_column = candidate
            break
    if label_column is None or metric_column not in enrichment_results.columns:
        return [], label_column

    ranking = enrichment_results[[label_column, metric_column]].copy()
    ranking[label_column] = ranking[label_column].astype("string").str.strip()
    ranking.loc[ranking[label_column].str.lower().isin(_INVALID_LABELS), label_column] = pd.NA
    ranking[metric_column] = pd.to_numeric(ranking[metric_column], errors="coerce")
    ranking = ranking.dropna(subset=[label_column, metric_column])
    if ranking.empty:
        return [], label_column
    medians = ranking.groupby(label_column, observed=True)[metric_column].median()
    return medians.sort_values(ascending=False, kind="stable").index.astype(str).tolist(), label_column


def _normalise_bed_coordinates(content: bytes) -> tuple[list[str], bytes]:
    """Return unique coordinate IDs and a normalized three-column BED payload."""
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("The selected BED must be UTF-8 text.") from exc

    loci: list[str] = []
    lines: list[str] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(("#", "track", "browser")):
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            raise ValueError(f"BED line {line_number} requires at least three tab-separated columns.")
        chrom = fields[0].strip()
        try:
            start, end = int(fields[1]), int(fields[2])
        except ValueError as exc:
            raise ValueError(f"BED line {line_number} start/end must be integers.") from exc
        if not chrom or start < 0 or end <= start:
            raise ValueError(f"BED line {line_number} must satisfy chromosome and 0 <= start < end.")
        locus = f"{chrom}:{start}-{end}"
        if locus in seen:
            continue
        seen.add(locus)
        loci.append(locus)
        lines.append(f"{chrom}\t{start}\t{end}\n")
    if not loci:
        raise ValueError("The selected BED contains no valid genomic intervals.")
    return loci, "".join(lines).encode("utf-8")


def _use_static_colocalization_heatmap(matrix: pd.DataFrame) -> bool:
    return (len(matrix) > REFERENCE_COLOC_STATIC_ROW_THRESHOLD
            or matrix.size > STATIC_HEATMAP_CELL_THRESHOLD)


@st.cache_data(show_spinner=False, scope="session", max_entries=1)
def _selected_track_matrix(
    database_path: str,
    bed_bytes: bytes,
    selected_factors: tuple[str, ...],
    track_label_pairs: tuple[tuple[str, str], ...],
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Run the sparse matrix backend and materialize selected tracks only."""
    selected = set(selected_factors)
    exact_lookup: dict[str, str] = {}
    clean_lookup: dict[str, str] = {}
    for track_name, label in track_label_pairs:
        if label not in selected:
            continue
        exact_lookup[str(track_name)] = str(label)
        clean_lookup[_clean_track_name(track_name)] = str(label)

    result = PeakSigEngine().matrix(database_path, bed_bytes, MatrixMode.BINARY)
    columns = result.columns.copy()
    columns["factor"] = [
        exact_lookup.get(str(name), clean_lookup.get(_clean_track_name(name)))
        for name in columns["track_name"]
    ]
    columns = columns[columns["factor"].isin(selected)].copy()
    if columns.empty:
        return pd.DataFrame(index=result.rows["name"].astype(str)), ()

    old_to_new = {
        int(old_id): new_id for new_id, old_id in enumerate(columns["col_id"].astype(int).tolist())
    }
    entries = result.entries[result.entries["col_id"].isin(old_to_new)].copy()
    if entries.empty:
        values = np.zeros((len(result.rows), len(columns)), dtype=np.uint8)
    else:
        new_columns = entries["col_id"].astype(int).map(old_to_new).to_numpy()
        binary_scores = (pd.to_numeric(entries["score"], errors="coerce").fillna(0) > 0).astype(np.uint8)
        values = csr_matrix(
            (binary_scores, (entries["row_id"].astype(int).to_numpy(), new_columns)),
            shape=(len(result.rows), len(columns)),
            dtype=np.uint8,
        ).toarray()

    matrix = pd.DataFrame(
        values,
        index=result.rows["name"].astype(str).to_numpy(),
        columns=columns["track_name"].astype(str).to_numpy(),
    )
    return matrix, tuple(columns["factor"].astype(str).tolist())


def _aggregate_factor_overlap(
    track_matrix: pd.DataFrame,
    track_factors: tuple[str, ...],
    selected_factors: list[str],
) -> pd.DataFrame:
    factor_series = pd.Series(track_factors, index=track_matrix.columns, dtype="string")
    aggregated = pd.DataFrame(index=track_matrix.index)
    for factor in selected_factors:
        factor_columns = factor_series[factor_series == factor].index.tolist()
        aggregated[factor] = (
            (track_matrix[factor_columns] > 0).mean(axis=1) * 100.0 if factor_columns else 0.0
        )
    return aggregated


def _pattern_order(values: np.ndarray) -> np.ndarray:
    """Order loci by total overlap, then by individual factor profiles."""
    if len(values) <= 1:
        return np.arange(len(values), dtype=int)
    keys = [-(values[:, index]) for index in reversed(range(values.shape[1]))]
    keys.append(-values.sum(axis=1))
    return np.lexsort(tuple(keys))


def _cluster_rows(
    matrix: pd.DataFrame,
    method: str,
    *,
    k: int = 4,
    seed: int = 42,
    cut_height: float = 0.52,
    linkage_method: str = "ward",
    min_group_size: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign clusters and return a deterministic cluster-aware row order."""
    values = np.nan_to_num(matrix.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    row_count = len(values)
    if row_count == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if method == "Pattern ordering (no groups)" or row_count < 2:
        return np.ones(row_count, dtype=int), _pattern_order(values)

    fit_positions = None
    fit_values = values
    if method == "Dynamic Tree Cut (DTC)" and row_count > REFERENCE_COLOC_DTC_FIT_LIMIT:
        fit_positions = np.linspace(0, row_count - 1, num=REFERENCE_COLOC_DTC_FIT_LIMIT, dtype=int)
        fit_values = values[fit_positions]

    unique_count = len(np.unique(fit_values, axis=0))
    if unique_count < 2:
        order = np.arange(row_count, dtype=int) if fit_positions is None else _pattern_order(values)
        return np.ones(row_count, dtype=int), order

    if method == "K-Means":
        cluster_count = max(2, min(int(k), row_count, unique_count))
        raw_labels = KMeans(
            n_clusters=cluster_count,
            random_state=int(seed),
            n_init=25,
        ).fit_predict(values) + 1
    else:
        links = linkage(fit_values, method=linkage_method)
        maximum_distance = float(links[:, 2].max()) if len(links) else 0.0
        if maximum_distance <= 0:
            raw_labels = np.ones(len(fit_values), dtype=int)
        else:
            raw_labels = fcluster(
                links,
                t=float(cut_height) * maximum_distance,
                criterion="distance",
            )

        counts = pd.Series(raw_labels).value_counts()
        valid = counts[counts >= max(1, int(min_group_size))].index.tolist()
        if not valid:
            valid = counts.head(min(2, len(counts))).index.tolist()
        if valid and len(valid) < len(counts):
            centroids = np.vstack([fit_values[raw_labels == label].mean(axis=0) for label in valid])
            reassigned = raw_labels.copy()
            for position, label in enumerate(raw_labels):
                if label not in valid:
                    reassigned[position] = valid[
                        int(np.argmin(np.linalg.norm(centroids - fit_values[position], axis=1)))
                    ]
            raw_labels = reassigned
        if fit_positions is not None:
            fit_labels = raw_labels
            cluster_ids = np.unique(fit_labels)
            centroids = np.vstack([fit_values[fit_labels == label].mean(axis=0) for label in cluster_ids])
            raw_labels = cluster_ids[cKDTree(centroids).query(values)[1]]
            raw_labels[fit_positions] = fit_labels

    # Present groups from the strongest overall co-localization signal to the
    # weakest, independent of the arbitrary labels returned by the algorithm.
    # Group size and the original numeric label provide deterministic tie-breaks.
    group_summary = pd.DataFrame(
        {
            "label": np.unique(raw_labels),
            "mean_signal": [
                float(values[raw_labels == label].mean()) for label in np.unique(raw_labels)
            ],
            "size": [int(np.sum(raw_labels == label)) for label in np.unique(raw_labels)],
        }
    )
    cluster_order = (
        group_summary.sort_values(
            ["mean_signal", "size", "label"],
            ascending=[False, False, True],
            kind="stable",
        )["label"]
        .tolist()
    )
    remap = {label: index + 1 for index, label in enumerate(cluster_order)}
    labels = np.array([remap[label] for label in raw_labels], dtype=int)

    ordered_positions: list[int] = []
    for cluster in sorted(np.unique(labels)):
        members = np.flatnonzero(labels == cluster)
        local_order = _pattern_order(values[members])
        ordered_positions.extend(members[local_order].tolist())
    return labels, np.asarray(ordered_positions, dtype=int)


def _cluster_colorscale(cluster_count: int) -> list[list[object]]:
    palette = [matplotlib.colors.to_hex(plt.get_cmap("Set1")(index)) for index in range(9)]
    if cluster_count > 9:
        palette.extend(matplotlib.colors.to_hex(plt.get_cmap("Dark2")(index)) for index in range(8))
    count = max(1, cluster_count)
    scale: list[list[object]] = []
    for index in range(count):
        color = palette[index % len(palette)]
        scale.extend([[index / count, color], [(index + 1) / count, color]])
    return scale


def _co_localization_figure(
    matrix: pd.DataFrame,
    labels: np.ndarray,
    method: str,
) -> go.Figure:
    cluster_count = int(labels.max()) if len(labels) else 1
    show_groups = method != "Pattern ordering (no groups)"
    column_groups = list(matrix.attrs.get("column_groups", []))
    show_column_annotation = len(column_groups) == matrix.shape[1] and matrix.shape[1] > 0
    annotation_overlap = bool(matrix.attrs.get("preaggregated_percent", False))
    show_annotation_legend = show_column_annotation and not annotation_overlap
    row_count = 2 if show_column_annotation else 1
    matrix_row = 2 if show_column_annotation else 1
    figure = make_subplots(
        rows=row_count,
        cols=2 if show_groups else 1,
        column_widths=[0.035, 0.965] if show_groups else [1.0],
        row_heights=[0.045, 0.955] if show_column_annotation else [1.0],
        # Keep the cluster strip and the main matrix on the same interactive
        # row range. Plotly then applies box-zoom, wheel-zoom and autorange to
        # both panels instead of leaving the left annotation at full height.
        shared_yaxes="rows",
        horizontal_spacing=0.012,
        vertical_spacing=0.012,
    )
    heatmap_column = 2 if show_groups else 1
    y_positions = np.arange(len(matrix))

    if show_column_annotation:
        ordered_categories = list(dict.fromkeys(str(value) for value in column_groups))
        category_lookup = {category: index for index, category in enumerate(ordered_categories)}
        category_codes = np.array(
            [[category_lookup[str(value)] for value in column_groups]], dtype=float
        )
        category_colors = top_annotation_colors(len(ordered_categories))
        denominator = max(1, len(category_colors))
        category_scale: list[list[object]] = []
        for index, color in enumerate(category_colors):
            category_scale.extend(
                [[index / denominator, color], [(index + 1) / denominator, color]]
            )
        figure.add_trace(
            go.Heatmap(
                z=category_codes,
                x=list(matrix.columns),
                y=["Annotation"],
                customdata=np.asarray([column_groups], dtype=object),
                colorscale=category_scale,
                zmin=0,
                zmax=max(1, len(ordered_categories) - 1),
                showscale=False,
                hovertemplate="Annotation: %{customdata}<extra></extra>",
            ),
            row=1,
            col=heatmap_column,
        )

    if show_groups:
        cluster_hover = np.empty((len(matrix), 1, 2), dtype=object)
        cluster_hover[:, 0, 0] = labels
        cluster_hover[:, 0, 1] = matrix.index.astype(str)
        figure.add_trace(
            go.Heatmap(
                z=(labels - 1).reshape(-1, 1),
                x=["Group"],
                y=y_positions,
                customdata=cluster_hover,
                colorscale=_cluster_colorscale(cluster_count),
                zmin=0,
                zmax=max(1, cluster_count - 1),
                showscale=False,
                hovertemplate=(
                    "Cluster %{customdata[0]}<br>"
                    "Coordinate: %{customdata[1]}<extra></extra>"
                ),
            ),
            row=matrix_row,
            col=1,
        )

    locus_hover = np.repeat(matrix.index.to_numpy()[:, None], matrix.shape[1], axis=1)
    figure.add_trace(
        go.Heatmap(
            z=matrix.to_numpy(dtype=float),
            x=list(matrix.columns),
            y=y_positions,
            customdata=locus_hover,
            colorscale=[[0.0, "#FFFFFF"], [0.35, "#9ECAE1"], [1.0, "#08519C"]],
            zmin=0,
            zmax=100,
            colorbar=dict(title="Track<br>overlap (%)", thickness=16),
            hovertemplate=(
                "Coordinate: %{customdata}<br>Factor: %{x}<br>Overlapping tracks: %{z:.1f}%<extra></extra>"
            ),
        ),
        row=matrix_row,
        col=heatmap_column,
    )
    # Add legend-only traces after the heatmap so Plotly infers the categorical
    # x-axis from real heatmap columns instead of from empty scatter data.
    if show_annotation_legend:
        for category, color in zip(ordered_categories, category_colors):
            figure.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(symbol="square", size=10, color=color),
                    name=category,
                    legendgroup="column_annotation",
                    showlegend=True,
                    hoverinfo="skip",
                ),
                row=matrix_row,
                col=heatmap_column,
            )
    figure.update_layout(
        template="plotly_white",
        height=500 if show_annotation_legend else 420,
        margin=dict(
            l=25,
            r=95,
            t=20 if show_column_annotation else 125,
            b=190 if show_annotation_legend else 115 if annotation_overlap else 35,
        ),
        title=None,
        legend=(
            dict(
                title="Grouping annotation",
                orientation="h",
                x=0,
                xanchor="left",
                y=-0.43,
                yanchor="top",
                font=dict(size=10),
            )
            if show_annotation_legend
            else None
        ),
    )
    for column in range(1, heatmap_column + 1):
        figure.update_yaxes(
            autorange="reversed",
            showticklabels=False,
            title=None,
            showline=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="",
            row=matrix_row,
            col=column,
        )
    figure.update_xaxes(
        side="bottom" if show_column_annotation else "top",
        tickangle=-25 if annotation_overlap else -35,
        tickfont=dict(size=COLOCALIZATION_COLUMN_LABEL_FONT_SIZE),
        showticklabels=matrix.shape[1] <= 25,
        showline=False,
        mirror=False,
        showgrid=False,
        zeroline=False,
        ticks="",
        row=matrix_row,
        col=heatmap_column,
    )
    if show_column_annotation:
        figure.update_xaxes(
            showticklabels=False,
            showline=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="",
            row=1,
            col=heatmap_column,
        )
        figure.update_yaxes(
            showticklabels=False,
            showline=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="",
            row=1,
            col=heatmap_column,
        )
    if show_groups:
        figure.update_xaxes(
            showticklabels=False,
            showline=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="",
            row=matrix_row,
            col=1,
        )
        add_row_group_gaps(
            figure,
            labels,
            axis_pairs=((3, 3), (4, 4)) if show_column_annotation else ((1, 1), (2, 2)),
        )
    return figure


def _co_localization_static_png(
    matrix: pd.DataFrame,
    labels: np.ndarray,
    method: str,
    *,
    width_pixels: int = 1600,
    height_pixels: int = 850,
) -> tuple[bytes, bool]:
    """Render the reference co-localization landscape as one compact PNG.

    Unlike a Plotly heatmap, this sends only raster pixels to the browser and
    never duplicates locus/factor strings in a per-cell hover payload.
    """
    values = matrix.to_numpy(copy=False)
    group_values = np.asarray(labels, dtype=int)
    show_groups = method != "Pattern ordering (no groups)"
    column_groups = list(matrix.attrs.get("column_groups", []))
    show_column_annotation = (
        len(column_groups) == matrix.shape[1] and matrix.shape[1] > 0
    )
    annotation_overlap = bool(matrix.attrs.get("preaggregated_percent", False))
    show_annotation_legend = show_column_annotation and not annotation_overlap

    dpi = 160
    figure = Figure(
        figsize=(width_pixels / dpi, height_pixels / dpi),
        dpi=dpi,
        facecolor="white",
    )
    FigureCanvasAgg(figure)
    row_heights = [0.055, 0.945] if show_column_annotation else [1.0]
    # Reserve a dedicated grid column for the color bar. If colorbar() is
    # attached directly to the heatmap axis, Matplotlib shrinks only that axis
    # and leaves the top annotation wider than the matrix.
    column_widths = [0.035, 0.925, 0.04] if show_groups else [0.96, 0.04]
    grid = figure.add_gridspec(
        nrows=len(row_heights),
        ncols=len(column_widths),
        height_ratios=row_heights,
        width_ratios=column_widths,
        hspace=0.025,
        wspace=0.025,
    )
    matrix_row = 1 if show_column_annotation else 0
    heatmap_column = 1 if show_groups else 0
    colorbar_column = len(column_widths) - 1
    figure.subplots_adjust(
        left=0.035,
        right=0.94,
        top=0.96,
        bottom=0.22 if show_annotation_legend else 0.16 if matrix.shape[1] <= 25 else 0.06,
    )

    category_names: list[str] = []
    category_colors: list[str] = []
    if show_column_annotation:
        category_names = list(dict.fromkeys(str(value) for value in column_groups))
        category_lookup = {category: index for index, category in enumerate(category_names)}
        category_codes = np.asarray(
            [[category_lookup[str(value)] for value in column_groups]],
            dtype=np.int16,
        )
        category_colors = top_annotation_colors(len(category_names))
        annotation_axis = figure.add_subplot(grid[0, heatmap_column])
        annotation_axis.imshow(
            category_codes,
            aspect="auto",
            interpolation="nearest",
            cmap=matplotlib.colors.ListedColormap(category_colors),
            vmin=-0.5,
            vmax=max(0.5, len(category_names) - 0.5),
        )
        annotation_axis.set_axis_off()

    heatmap_axis = figure.add_subplot(grid[matrix_row, heatmap_column])
    overlap_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "peaksig_overlap",
        [(0.0, "#FFFFFF"), (0.35, "#9ECAE1"), (1.0, "#08519C")],
    )
    norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
    used_tilesig = False
    try:
        from peaksig.tilesig_heatmap import draw_tilesig_panel

        draw_tilesig_panel(heatmap_axis, values, overlap_cmap, norm)
        used_tilesig = True
    except ImportError:
        pass  # TileSig is an optional dependency.
    except Exception:
        _LOG.warning("TileSig could not render the reference co-localization heatmap; using the static fallback.")
        heatmap_axis.clear()
    if not used_tilesig:
        n_rows, n_cols = values.shape
        pixels = max(1, round(heatmap_axis.bbox.height))
        n_preview_rows = min(n_rows, pixels)
        preview_rows = ((np.arange(n_preview_rows) + 0.5) * n_rows / n_preview_rows).astype(np.intp)
        heatmap_axis.imshow(
            values[preview_rows], extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5),
            aspect="auto", interpolation="nearest", cmap=overlap_cmap, norm=norm,
        )
    heatmap_axis.set_yticks([])
    heatmap_axis.set_ylabel("")
    for spine in heatmap_axis.spines.values():
        spine.set_visible(False)

    if matrix.shape[1] <= 25:
        heatmap_axis.set_xticks(np.arange(matrix.shape[1]))
        heatmap_axis.set_xticklabels(
            matrix.columns.astype(str),
            rotation=25 if show_column_annotation else 35,
            rotation_mode="anchor",
            ha="right" if show_column_annotation else "left",
            va="top" if show_column_annotation else "bottom",
            fontsize=7 if not annotation_overlap else 8,
        )
        heatmap_axis.tick_params(
            axis="x",
            top=not show_column_annotation,
            bottom=show_column_annotation,
            labeltop=not show_column_annotation,
            labelbottom=show_column_annotation,
            length=0,
            pad=3,
        )
    else:
        heatmap_axis.set_xticks([])

    cluster_axis = None
    if show_groups:
        cluster_count = max(1, int(group_values.max()) if len(group_values) else 1)
        cluster_colors = [
            str(_cluster_colorscale(cluster_count)[index * 2][1])
            for index in range(cluster_count)
        ]
        cluster_axis = figure.add_subplot(grid[matrix_row, 0], sharey=heatmap_axis)
        cluster_axis.imshow(
            (group_values - 1).reshape(-1, 1),
            aspect="auto",
            interpolation="nearest",
            cmap=matplotlib.colors.ListedColormap(cluster_colors),
            vmin=-0.5,
            vmax=max(0.5, cluster_count - 0.5),
            rasterized=True,
        )
        cluster_axis.set_axis_off()

    if len(group_values) > 1 and show_groups:
        boundaries = np.flatnonzero(group_values[1:] != group_values[:-1]) + 0.5
        for boundary in boundaries:
            heatmap_axis.axhline(boundary, color="white", linewidth=1.1)
            if cluster_axis is not None:
                cluster_axis.axhline(boundary, color="white", linewidth=1.1)

    colorbar_axis = figure.add_subplot(grid[matrix_row, colorbar_column])
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=overlap_cmap), cax=colorbar_axis)
    colorbar.set_label("Track overlap (%)", fontsize=8, fontweight="bold")
    colorbar.ax.tick_params(labelsize=7, length=2)
    colorbar.outline.set_linewidth(0.5)

    if show_annotation_legend:
        handles = [
            matplotlib.patches.Patch(color=color, label=category)
            for category, color in zip(category_names, category_colors)
        ]
        figure.legend(
            handles=handles,
            title="Grouping annotation",
            loc="lower left",
            bbox_to_anchor=(0.04, 0.01),
            ncol=max(1, min(4, len(handles))),
            frameon=False,
            fontsize=7,
            title_fontsize=8,
        )

    output = io.BytesIO()
    figure.savefig(
        output,
        format="png",
        dpi=dpi,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    return output.getvalue(), used_tilesig


def _factor_overlap_summary_figure(
    matrix: pd.DataFrame,
    labels: np.ndarray,
    method: str,
    *,
    values_are_percent: bool = False,
) -> go.Figure:
    """Summarize the percentage of loci with each factor overlap by cluster."""
    group_values = np.asarray(labels, dtype=int)
    unique_groups = sorted(np.unique(group_values).tolist())
    colorscale = _cluster_colorscale(len(unique_groups))
    figure = go.Figure()

    for group_index, group_value in enumerate(unique_groups):
        mask = group_values == group_value
        if mask.any() and values_are_percent:
            percentages = matrix.iloc[mask].mean(axis=0)
        elif mask.any():
            percentages = (matrix.iloc[mask] > 0).mean(axis=0).mul(100.0)
        else:
            percentages = pd.Series(0.0, index=matrix.columns)
        color = colorscale[min(group_index * 2, len(colorscale) - 1)][1]
        label = (
            f"Cluster {group_value}"
            if method != "Pattern ordering (no groups)"
            else "All displayed loci"
        )
        figure.add_trace(go.Bar(
            x=percentages.reindex(matrix.columns).to_numpy(dtype=float),
            y=list(matrix.columns),
            orientation="h",
            name=label,
            marker=dict(color=color, line=dict(color="#333333", width=0.5)),
            hovertemplate=(
                f"<b>{label}</b><br><b>Factor:</b> %{{y}}"
                "<br><b>Loci with overlap:</b> %{x:.1f}%<extra></extra>"
            ),
        ))

    figure.update_layout(
        title=None,
        barmode="group",
        xaxis=dict(
            title="Mean track overlap (%)" if values_are_percent else "Loci with factor overlap (%)",
            range=[0, 100],
            side="top",
        ),
        yaxis=dict(title=None, autorange="reversed", tickfont=dict(size=16)),
        height=420,
        margin=dict(l=95, r=25, t=65, b=90),
        legend=dict(
            orientation="h",
            x=0.0,
            xanchor="left",
            y=-0.22,
            yanchor="top",
            title=None,
            font=dict(size=CLUSTER_LEGEND_FONT_SIZE),
        ),
        template="plotly_white",
    )
    return figure


def render_reference_colocalization(
    *,
    key_prefix: str,
    current_input: str,
    input_files: Mapping[str, bytes],
    enrichment_results: Mapping[str, pd.DataFrame],
    active_database: str,
    metric_column: str,
    enrichment_group_filter: Mapping[str, object] | None = None,
) -> None:
    """Render the post-enrichment co-localization workflow."""
    st.divider()
    st.subheader("🧬 Co-localization analysis")
    st.caption(
        "Build a query-locus × enriched-factor overlap matrix. Values show the percentage "
        "of reference tracks for each factor that overlap each query locus."
    )

    available_inputs = [name for name in enrichment_results if name in input_files]
    if not available_inputs:
        st.info("The uploaded BED input is unavailable. Re-upload the query file to build the matrix.")
        return

    input_col, factor_col = st.columns([1.15, 2.0], vertical_alignment="bottom")
    input_key = f"{key_prefix}_input"
    default_index = available_inputs.index(current_input) if current_input in available_inputs else 0
    selected_input = input_col.selectbox(
        "Input BED file",
        options=available_inputs,
        index=default_index,
        key=input_key,
        help="Choose which analyzed query file should be converted into a locus-by-factor co-localization matrix.",
    )

    selected_results = enrichment_results[selected_input]
    ranked_factors, label_column = _rank_factor_labels(selected_results, metric_column)
    if not ranked_factors or label_column is None:
        st.info("No factor or track labels are available for co-localization in this result.")
        return

    scope_key_prefix = f"{key_prefix}_factor_scope"
    scope_database_signature = f"{scope_key_prefix}_default_database"
    if st.session_state.get(scope_database_signature) != active_database:
        is_sclc_reference = str(active_database).strip().casefold() == "sclc (cell line)"
        st.session_state[f"{scope_key_prefix}_annotation_scope"] = (
            GROUP_ONE_FACTOR if is_sclc_reference else MATCH_ENRICHMENT_FILTER
        )
        if is_sclc_reference:
            st.session_state[f"{scope_key_prefix}_group_annotation"] = "Subtype"
        else:
            st.session_state.pop(f"{scope_key_prefix}_group_annotation", None)
        for state_key in list(st.session_state):
            if state_key.startswith(f"{scope_key_prefix}_group_categories::"):
                st.session_state.pop(state_key, None)
        st.session_state[scope_database_signature] = active_database

    annotation_scope = render_factor_annotation_scope(
        selected_results,
        key_prefix=scope_key_prefix,
        enrichment_filter=enrichment_group_filter,
    )
    scoped_factor_options = apply_factor_annotation_scope(selected_results, annotation_scope)
    scoped_ranked_factors, scoped_label_column = _rank_factor_labels(
        scoped_factor_options,
        metric_column,
    )
    if scoped_ranked_factors and scoped_label_column is not None:
        ranked_factors = scoped_ranked_factors
        label_column = scoped_label_column

    selection_key = f"{key_prefix}_factors"
    signature_key = f"{key_prefix}_factor_default_signature"
    if annotation_scope["mode"] == GROUP_ONE_FACTOR:
        grouped_factor = factor_col.selectbox(
            f"Factor / label from {active_database}",
            options=ranked_factors,
            key=f"{key_prefix}_single_factor",
            help="Grouped annotation display accepts one factor so its underlying tracks can be compared.",
        )
        selected_factors = [grouped_factor]
    else:
        default_signature = (
            selected_input,
            active_database,
            metric_column,
            tuple(ranked_factors[:5]),
        )
        if st.session_state.get(signature_key) != default_signature:
            st.session_state[selection_key] = ranked_factors[:5]
            st.session_state[signature_key] = default_signature
        selected_factors = factor_col.multiselect(
            f"Factors / labels from {active_database}",
            options=ranked_factors,
            key=selection_key,
            select_all=False,
            max_selections=10,
            help=f"Defaults to the five highest median {metric_column} values for the selected input.",
        )

    method_col, parameter_col = st.columns([1, 2])
    clustering_method = method_col.selectbox(
        "Clustering method",
        options=["K-Means", "Dynamic Tree Cut (DTC)", "Pattern ordering (no groups)"],
        key=f"{key_prefix}_method",
        help="Group loci with similar factor-overlap patterns, or order them without assigning clusters.",
    )

    method_parameters: dict[str, object] = {}
    if clustering_method == "K-Means":
        method_parameters["k"] = parameter_col.number_input(
            "Number of clusters (k)",
            min_value=2,
            max_value=30,
            value=4,
            step=1,
            key=f"{key_prefix}_kmeans_k",
            help="Set the number of locus clusters created by K-means.",
        )
        method_parameters["seed"] = 42
    elif clustering_method == "Dynamic Tree Cut (DTC)":
        cut_col, linkage_col, min_size_col = parameter_col.columns(3)
        method_parameters["cut_height"] = cut_col.slider(
            "Cut height",
            min_value=0.10,
            max_value=0.90,
            value=0.52,
            step=0.01,
            key=f"{key_prefix}_dtc_cut",
            help="Lower values split the hierarchical tree into more, smaller clusters.",
        )
        method_parameters["linkage_method"] = linkage_col.selectbox(
            "Linkage",
            options=["ward", "average", "complete"],
            key=f"{key_prefix}_dtc_linkage",
            help="Choose how distances between locus clusters are combined during hierarchical clustering.",
        )
        method_parameters["min_group_size"] = min_size_col.number_input(
            "Min group size",
            min_value=2,
            max_value=1000,
            value=25,
            step=5,
            key=f"{key_prefix}_dtc_min_size",
            help="Clusters smaller than this threshold are reassigned to a larger neighboring cluster.",
        )
    else:
        parameter_col.caption("Rows are ordered by their selected-factor overlap pattern.")

    exclude_zero_overlap = st.checkbox(
        "Exclude loci with zero overlap",
        value=True,
        key=f"{key_prefix}_exclude_zero_overlap",
        help="Remove loci that have no overlap in any selected factor or annotation category before grouping. "
             "The filter also applies to the summary and downloads.",
    )

    example_run_requested = st.session_state.pop("s_example_pending_coloc", False)
    run_clicked = st.button(
        "🧬 Run co-localization analysis",
        type="primary",
        key=f"{key_prefix}_run_btn",
    ) or example_run_requested
    requested_signature = (
        selected_input,
        active_database,
        metric_column,
        tuple(selected_factors),
        scope_signature(annotation_scope),
        clustering_method,
        exclude_zero_overlap,
        tuple(sorted(method_parameters.items())),
    )

    if run_clicked and not selected_factors:
        st.warning("Select at least one factor or label before running co-localization.")
    elif run_clicked:
        loci, matrix_bed = _normalise_bed_coordinates(input_files[selected_input])
        selected_set = set(selected_factors)
        scoped_results = apply_factor_annotation_scope(selected_results, annotation_scope)
        if label_column == "track_name":
            candidate_pairs = zip(
                scoped_results["track_name"],
                scoped_results["track_name"],
            )
        else:
            candidate_pairs = zip(
                scoped_results["track_name"],
                scoped_results[label_column],
            )
        track_label_pairs = tuple(
            (str(track_name), str(label))
            for track_name, label in candidate_pairs
            if pd.notna(track_name) and pd.notna(label) and str(label) in selected_set
        )
        with st.spinner(
            f"Building co-localization matrix for {len(loci):,} loci and "
            f"{len(selected_factors)} selected factors…"
        ):
            try:
                track_matrix, track_factors = _selected_track_matrix(
                    db_config[active_database]["path"],
                    matrix_bed,
                    tuple(selected_factors),
                    track_label_pairs,
                )
                ordered_track_matrix = track_matrix.reindex(index=loci, fill_value=0)
                if annotation_scope["grouped"]:
                    factor_rows = scoped_results[
                        scoped_results[label_column].astype("string").str.strip().isin(selected_set)
                    ].copy()
                    factor_matrix, _, _ = prepare_grouped_factor_matrix(
                        ordered_track_matrix,
                        factor_rows,
                        annotation_column=str(annotation_scope["annotation_column"] or ""),
                        display=str(annotation_scope["display"] or ""),
                    )
                else:
                    factor_matrix = _aggregate_factor_overlap(
                        ordered_track_matrix,
                        track_factors,
                        selected_factors,
                    )
                if exclude_zero_overlap:
                    nonzero_rows = (factor_matrix.to_numpy(copy=False) > 0).any(axis=1)
                    factor_matrix = factor_matrix.loc[nonzero_rows]
                labels, row_order = _cluster_rows(
                    factor_matrix,
                    clustering_method,
                    **method_parameters,
                )
                ordered_matrix = factor_matrix.iloc[row_order].copy()
                ordered_matrix.attrs = factor_matrix.attrs.copy()
                ordered_labels = labels[row_order]
                st.session_state[f"{key_prefix}_result"] = {
                    "signature": requested_signature,
                    "matrix": ordered_matrix,
                    "labels": ordered_labels,
                    "input_count": len(loci),
                }
            except Exception as exc:
                st.session_state.pop(f"{key_prefix}_result", None)
                st.error(f"Co-localization analysis failed: {exc}")

    cached = st.session_state.get(f"{key_prefix}_result")
    if not cached or cached.get("signature") != requested_signature:
        st.caption("Choose the input, factors and row-grouping method, then run the analysis.")
        return

    ordered_matrix = cached["matrix"]
    ordered_labels = np.asarray(cached["labels"], dtype=int)
    if ordered_matrix.empty or not np.any(ordered_matrix.to_numpy() > 0):
        st.warning("None of the selected factor tracks overlap the analyzed query loci.")
        return

    if exclude_zero_overlap and (removed_count := cached["input_count"] - len(ordered_matrix)) > 0:
        st.caption(f"Excluded {removed_count:,} loci with zero overlap across the displayed columns.")
    if clustering_method == "Dynamic Tree Cut (DTC)" and len(ordered_matrix) > REFERENCE_COLOC_DTC_FIT_LIMIT:
        st.caption(
            f"Dynamic Tree Cut fitted {REFERENCE_COLOC_DTC_FIT_LIMIT:,} evenly spaced loci; "
            "the remaining loci were assigned to the nearest fitted cluster by overlap profile."
        )
    group_count = int(len(np.unique(ordered_labels)))
    st.caption(
        f"{len(ordered_matrix):,} loci · {len(ordered_matrix.columns)} displayed columns · "
        f"{group_count if clustering_method != 'Pattern ordering (no groups)' else 0} clusters"
    )
    heatmap_column, summary_column = st.columns(2, gap="large")
    use_static_heatmap = _use_static_colocalization_heatmap(ordered_matrix)
    heatmap_figure = None
    heatmap_png = None
    if use_static_heatmap:
        if "static_heatmap" not in cached:
            cached["static_heatmap"] = _co_localization_static_png(ordered_matrix, ordered_labels, clustering_method)
        heatmap_png, used_tilesig = cached["static_heatmap"]
    else:
        heatmap_figure = _co_localization_figure(
            ordered_matrix, ordered_labels, clustering_method
        )
    summary_matrix = (
        aggregate_matrix_by_annotation(ordered_matrix)
        if annotation_scope["grouped"]
        else ordered_matrix
    )
    summary_figure = _factor_overlap_summary_figure(
        summary_matrix,
        ordered_labels,
        clustering_method,
        values_are_percent=bool(annotation_scope["grouped"]),
    )
    with heatmap_column:
        st.markdown("#### Selected-factor co-localization across query loci")
        if use_static_heatmap:
            st.image(heatmap_png, width="stretch")
            st.warning(STATIC_HEATMAP_WARNING)
            if used_tilesig:
                st.caption("Static heatmap rendered with TileSig. Download the matrix for exact per-locus values.")
            st.download_button(
                "🖼️ Download static heatmap (.PNG)",
                data=heatmap_png,
                file_name=f"PeakSig_{selected_input}_co_localization.png",
                mime="image/png",
                key=f"{key_prefix}_heatmap_download_png",
                width="stretch",
            )
        else:
            st.plotly_chart(
                apply_black_plot_text(heatmap_figure),
                width="stretch",
                key=f"{key_prefix}_heatmap",
            )
            render_plotly_figure_downloads(
                heatmap_figure,
                file_stem=f"PeakSig_{selected_input}_co_localization",
                key_prefix=f"{key_prefix}_heatmap_download",
                width=1100,
                height=650,
            )
    with summary_column:
        st.markdown(
            "#### Annotation/track overlap across clusters"
            if annotation_scope["grouped"]
            else "#### Factor overlap across clusters"
        )
        st.plotly_chart(
            apply_black_plot_text(summary_figure),
            width="stretch",
            key=f"{key_prefix}_factor_overlap_summary",
        )
        render_plotly_figure_downloads(
            summary_figure,
            file_stem=f"PeakSig_{selected_input}_cluster_factor_overlap",
            key_prefix=f"{key_prefix}_summary_download",
            width=1100,
            height=650,
        )

    def build_matrix_csv():
        export = ordered_matrix.copy(deep=False)
        export.insert(0, "Cluster", ordered_labels)
        return export.to_csv(index_label="Locus").encode("utf-8")

    matrix_download_column, bed_download_column = st.columns(2)
    matrix_download_column.download_button(
        "📥 Download ordered co-localization matrix",
        data=build_matrix_csv,
        file_name=f"PeakSig_{selected_input}_co_localization.csv",
        mime="text/csv",
        key=f"{key_prefix}_download_matrix",
        on_click="ignore",
        width="stretch",
    )
    bed_download_column.download_button(
        "📥 Download Cluster BEDs (.ZIP)",
        data=lambda: _cluster_bed_archive(ordered_matrix, ordered_labels),
        file_name=f"PeakSig_{selected_input}_co_localization_clusters.zip",
        mime="application/zip",
        key=f"{key_prefix}_download_cluster_beds",
        on_click="ignore",
        width="stretch",
    )
