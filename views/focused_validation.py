"""Reusable focused factor co-localization validation for clustered peak workflows."""

from __future__ import annotations

import hashlib
import re

import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from peaksig.colocalization_scope import (
    ANNOTATION_OVERLAP,
    GROUP_ONE_FACTOR,
    aggregate_matrix_by_annotation,
    apply_factor_annotation_scope,
    render_factor_annotation_scope,
    scope_signature,
)
from peaksig.heatmap_rendering import STATIC_HEATMAP_CELL_THRESHOLD, render_adaptive_heatmap
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_shell import render_plotly_figure_downloads
from views.motif_analysis import render_focused_motif_overlay
from views.tab8_gwas import (
    generate_factor_overlap_by_group,
    generate_combined_landscape_with_mini_hm,
    get_external_factor_matrix,
)


def _factor_ranking(
    enrichment_results: pd.DataFrame,
    metric_column: str,
) -> tuple[list[str], str | None]:
    """Return median-ranked factor labels available for focused validation."""
    if enrichment_results is None or enrichment_results.empty:
        return [], None

    factor_column = None
    for candidate in ("Factor", "factor", "TF", "feature", "name", "track_name"):
        if candidate in enrichment_results.columns:
            values = enrichment_results[candidate].astype("string").str.strip()
            valid = ~values.str.lower().isin(
                {"", "none", "unknown", "nan", "na", "null", "-", "unannotated"}
            )
            if valid.any():
                factor_column = candidate
                break
    if factor_column is None or metric_column not in enrichment_results.columns:
        return [], factor_column

    ranking_frame = enrichment_results[[factor_column, metric_column]].copy()
    labels = ranking_frame[factor_column].astype("string").str.strip()
    invalid = labels.str.lower().isin(
        {"", "none", "unknown", "nan", "na", "null", "-", "unannotated"}
    )
    ranking_frame[factor_column] = labels.mask(invalid)
    ranking_frame[metric_column] = pd.to_numeric(
        ranking_frame[metric_column], errors="coerce"
    )
    ranking_frame = ranking_frame.dropna(subset=[factor_column, metric_column])
    if ranking_frame.empty:
        return [], factor_column

    medians = ranking_frame.groupby(factor_column, observed=True)[metric_column].median()
    ranked = medians.sort_values(ascending=False, kind="mergesort").index.astype(str).tolist()
    return ranked, factor_column


def _preferred_factor_defaults(
    ranked_factors: list[str],
    requested_factors: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Resolve example factor names, including common TF aliases, to available labels."""
    if not requested_factors:
        return []

    def normalized(value: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(value).upper())

    aliases = {
        "TTF1": ("TTF1", "NKX2-1", "NKX2.1", "NKX21"),
    }
    normalized_options = {normalized(option): option for option in ranked_factors}
    selected: list[str] = []
    for requested in requested_factors:
        candidates = aliases.get(str(requested).upper(), (str(requested),))
        match = next(
            (
                normalized_options[normalized(candidate)]
                for candidate in candidates
                if normalized(candidate) in normalized_options
            ),
            None,
        )
        if match is not None and match not in selected:
            selected.append(match)
    return selected


def _input_groups(
    matrix_columns: list[str],
    sample_metadata: pd.DataFrame | None,
) -> list[str]:
    if sample_metadata is None or sample_metadata.empty or "Group" not in sample_metadata.columns:
        return ["Input samples"] * len(matrix_columns)

    metadata = sample_metadata.copy()
    if "Sample_ID" in metadata.columns:
        metadata = metadata.set_index("Sample_ID", drop=False)
    metadata.index = metadata.index.astype(str)
    return [
        str(metadata.loc[str(column), "Group"])
        if str(column) in metadata.index and pd.notna(metadata.loc[str(column), "Group"])
        else "Unannotated"
        for column in matrix_columns
    ]


def _cluster_scaffold(
    cluster_values: list,
    cluster_label: str,
) -> tuple[list[int], list[list], list[dict]]:
    # Match the cluster annotation used by the source Pattern/Pseudobulk heatmap:
    # sorted numeric labels, Set1/Dark2 colours, and grey for discarded/noise rows.
    unique_clusters = np.unique(np.asarray(cluster_values)).tolist()
    cluster_to_index = {cluster: index for index, cluster in enumerate(unique_clusters)}
    row_indices = [cluster_to_index[cluster] for cluster in cluster_values]

    set1 = plt.get_cmap("Set1")
    palette = [matplotlib.colors.to_hex(set1(index)) for index in range(9)]
    if len(unique_clusters) > 9:
        dark2 = plt.get_cmap("Dark2")
        palette.extend(matplotlib.colors.to_hex(dark2(index)) for index in range(8))

    count = max(1, len(unique_clusters))
    colors = []
    centers = []
    label_prefix = "P" if cluster_label.casefold().startswith("prototype") else "C"
    for index, cluster in enumerate(unique_clusters):
        color = "#CBD5E1" if cluster == 0 else palette[(int(cluster) - 1) % len(palette)]
        colors.extend([[index / count, color], [(index + 1) / count, color]])
        positions = [position for position, value in enumerate(cluster_values) if value == cluster]
        centers.append(
            {
                "cluster": cluster,
                "center": float(np.mean(positions)) if positions else 0.0,
                "text": f"{label_prefix}{cluster}" if cluster != 0 else "0",
            }
        )
    return row_indices, colors, centers


def render_cluster_focused_validation(
    *,
    step_title: str,
    key_prefix: str,
    cluster_df: pd.DataFrame,
    source_matrix: pd.DataFrame,
    enrichment_results: pd.DataFrame,
    active_database: str,
    metric_column: str,
    cluster_label: str,
    sample_metadata: pd.DataFrame | None = None,
    source_column_groups: list[str] | tuple[str, ...] | None = None,
    continuous_source: bool = False,
    continuous_ceiling: float | None = None,
    enrichment_group_filter: dict[str, object] | None = None,
    column_label_font_size: int | None = None,
    tilesig_row_limit: int | None = None,
) -> None:
    """Render a focused factor/motif landscape aligned to clustered input peaks."""
    st.divider()
    st.subheader(f"{step_title}: Factor Co-localization Validation")
    st.caption(
        "Reuses the exact peak subset, row order, column order, and pattern colours from "
        "the clustered heatmap above, then adds selected Step 3 factors. Optional motif "
        "results can be added as a third heatmap."
    )

    if not active_database:
        st.info("Run the preceding PeakSig enrichment step before building the focused landscape.")
        return

    ranked_factors, factor_column = _factor_ranking(enrichment_results, metric_column)
    if not ranked_factors or factor_column is None:
        st.info("No factor annotations are available for focused validation in this reference collection.")
        return

    source = source_matrix.copy()
    source.index = source.index.astype(str)
    ordered_clusters = cluster_df.copy()
    ordered_clusters["peak_id"] = ordered_clusters["peak_id"].astype(str)
    ordered_clusters = ordered_clusters[ordered_clusters["peak_id"].isin(source.index)].copy()
    if ordered_clusters.empty:
        st.warning("No clustered peaks could be matched back to the input matrix.")
        return

    ordered_loci = tuple(ordered_clusters["peak_id"].tolist())
    main_matrix = source.reindex(index=ordered_loci).fillna(0)

    annotation_scope = render_factor_annotation_scope(
        enrichment_results,
        key_prefix=f"{key_prefix}_factor_scope",
        enrichment_filter=enrichment_group_filter,
    )
    scoped_enrichment = apply_factor_annotation_scope(enrichment_results, annotation_scope)
    scoped_ranked, scoped_factor_column = _factor_ranking(scoped_enrichment, metric_column)
    if scoped_ranked and scoped_factor_column is not None:
        ranked_factors = scoped_ranked
        factor_column = scoped_factor_column

    preferred_factors = _preferred_factor_defaults(
        ranked_factors,
        st.session_state.get(f"{key_prefix}_preferred_factors"),
    )
    default_factors = preferred_factors or ranked_factors[:3]
    default_signature = (
        str(active_database),
        str(metric_column),
        tuple(default_factors),
    )
    signature_key = f"{key_prefix}_default_signature"
    selection_key = f"{key_prefix}_factors"
    if (
        st.session_state.get(signature_key) != default_signature
        or selection_key not in st.session_state
    ):
        st.session_state[selection_key] = default_factors
        st.session_state[signature_key] = default_signature

    # A form buffers searches and selections locally in the browser. This avoids
    # rerunning and redrawing the complete workflow while a factor name is typed.
    with st.form(f"{key_prefix}_factor_form", clear_on_submit=False):
        factor_col, mode_col = st.columns([2.5, 1.5])
        if annotation_scope["mode"] == GROUP_ONE_FACTOR:
            selected_factors = [
                factor_col.selectbox(
                    f"Select one factor from {active_database}",
                    options=ranked_factors,
                    key=f"{key_prefix}_single_factor",
                    help=(
                        "Grouped annotation display accepts one factor so its individual "
                        "reference tracks or category-level overlap rates can be compared."
                    ),
                )
            ]
        else:
            selected_factors = factor_col.multiselect(
                f"Select factor(s) from {active_database}",
                options=ranked_factors,
                key=selection_key,
                select_all=False,
                max_selections=10,
                help=(
                    f"Defaults to the three highest median {metric_column} values from the preceding "
                    "enrichment results. Select up to 10 factors."
                ),
            )
        if annotation_scope["grouped"]:
            display_mode = (
                "Track Overlap Rate (%)"
                if annotation_scope["display"] == ANNOTATION_OVERLAP
                else "Binary (≥1 Overlap)"
            )
            mode_col.caption("The grouped-annotation display mode is selected above.")
        else:
            display_mode = mode_col.radio(
                "Aggregated factor display",
                options=["Track Overlap Rate (%)", "Binary (≥1 Overlap)"],
                index=0,
                key=f"{key_prefix}_display_mode",
                help="Show the percentage of factor tracks overlapping each locus or reduce it to binary presence.",
            )
        build_clicked = st.form_submit_button(
            "🧬 Build Focused Co-localization Matrix",
            type="primary",
        )
    build_clicked = build_clicked or st.session_state.pop(
        f"{key_prefix}_example_pending_build", False
    )

    locus_signature = hashlib.sha1("\n".join(ordered_loci).encode("utf-8")).hexdigest()
    requested_signature = (
        str(active_database),
        tuple(selected_factors),
        scope_signature(annotation_scope),
        locus_signature,
    )
    if build_clicked and not selected_factors:
        st.warning("Select at least one factor before building the focused matrix.")
    elif build_clicked:
        with st.spinner(
            f"Running PeakSig matrix analysis for {len(selected_factors)} selected factor(s)…"
        ):
            factor_matrix, factor_labels = get_external_factor_matrix(
                db_key=active_database,
                ordered_loci=ordered_loci,
                selected_factors=tuple(selected_factors),
                annotation_column=str(annotation_scope["annotation_column"] or ""),
                annotation_values=tuple(annotation_scope["categories"]),
                grouped_annotation=(
                    str(annotation_scope["annotation_column"] or "")
                    if annotation_scope["grouped"]
                    else ""
                ),
                grouped_display=str(annotation_scope["display"] or ""),
            )
        if factor_matrix.empty:
            st.session_state.pop(f"{key_prefix}_matrix_result", None)
            st.warning("No matching factor tracks were found in the selected reference collection.")
        else:
            st.session_state[f"{key_prefix}_matrix_result"] = {
                "signature": requested_signature,
                "matrix": factor_matrix,
                "labels": factor_labels,
            }

    cached = st.session_state.get(f"{key_prefix}_matrix_result")
    if not cached or cached.get("signature") != requested_signature:
        st.caption("Build the focused matrix after choosing the factors to display.")
        return

    factor_matrix = cached["matrix"]
    factor_labels = cached["labels"]
    display_factors = (
        list(factor_matrix.columns)
        if annotation_scope["grouped"]
        else list(selected_factors)
    )
    values_are_percent = bool(factor_matrix.attrs.get("preaggregated_percent", False))
    factor_column_groups = list(factor_matrix.attrs.get("column_groups", [])) or None
    motif_matrix, motif_mode = render_focused_motif_overlay(
        list(ordered_loci), key_prefix=f"{key_prefix}_motif"
    )

    row_indices, row_colors, cluster_centers = _cluster_scaffold(
        ordered_clusters["cluster"].tolist(), cluster_label
    )
    main_groups = list(source_column_groups or [])
    if len(main_groups) != len(main_matrix.columns):
        main_groups = _input_groups(list(main_matrix.columns), sample_metadata)
    figure = generate_combined_landscape_with_mini_hm(
        main_mat_df=main_matrix,
        main_col_groups=main_groups,
        main_group_col_name="Input group",
        tf_sub_mat=factor_matrix,
        tf_col_factors=factor_labels,
        ordered_loci=list(ordered_loci),
        selected_factors=display_factors,
        heatmap_mode=display_mode,
        row_clusters_or_classes=row_indices,
        row_color_map=row_colors,
        cluster_centers=cluster_centers,
        title_suffix=f"{cluster_label} landscape vs. {active_database}",
        motif_mat_df=motif_matrix,
        motif_display_mode=motif_mode,
        main_matrix_mode="continuous" if continuous_source else "binary",
        main_continuous_ceiling=continuous_ceiling,
        tf_values_are_percent=values_are_percent,
        tf_column_groups=factor_column_groups,
        show_tf_top_annotation=bool(annotation_scope["grouped"]),
        column_label_font_size=column_label_font_size,
        omit_static_hover=tilesig_row_limit is not None,
    )
    render_adaptive_heatmap(
        figure,
        key=f"{key_prefix}_landscape",
        prefer_tilesig=tilesig_row_limit is not None,
        threshold=0 if tilesig_row_limit is not None and len(ordered_loci) > tilesig_row_limit else STATIC_HEATMAP_CELL_THRESHOLD,
    )
    render_plotly_figure_downloads(
        figure,
        file_stem=f"PeakSig_{key_prefix}_factor_colocalization",
        key_prefix=f"{key_prefix}_landscape_download",
        width=1600,
        height=900,
    )
    summary_matrix = (
        aggregate_matrix_by_annotation(factor_matrix)
        if annotation_scope["grouped"]
        else factor_matrix
    )
    summary_factors = (
        list(summary_matrix.columns)
        if annotation_scope["grouped"]
        else display_factors
    )
    summary_labels = (
        list(summary_matrix.columns)
        if annotation_scope["grouped"]
        else factor_labels
    )
    summary_figure = generate_factor_overlap_by_group(
        tf_sub_mat=summary_matrix,
        tf_col_factors=summary_labels,
        selected_factors=summary_factors,
        row_groups=row_indices,
        row_color_map=row_colors,
        group_centers=cluster_centers,
        group_title=cluster_label,
        values_are_percent=bool(annotation_scope["grouped"]),
    )
    st.plotly_chart(
        apply_black_plot_text(summary_figure),
        width="stretch",
        key=f"{key_prefix}_factor_summary",
    )
    summary_figure_export_col, matrix_export_col = st.columns(2)
    render_plotly_figure_downloads(
        summary_figure,
        file_stem=f"PeakSig_{key_prefix}_factor_overlap_summary",
        key_prefix=f"{key_prefix}_summary_download",
        width=1200,
        height=700,
        container=summary_figure_export_col,
    )
    matrix_export_col.download_button(
        "📥 Download focused factor overlap matrix",
        factor_matrix.to_csv().encode("utf-8"),
        file_name=f"PeakSig_{key_prefix}_focused_factor_matrix.csv",
        mime="text/csv",
        key=f"{key_prefix}_matrix_download",
    )
