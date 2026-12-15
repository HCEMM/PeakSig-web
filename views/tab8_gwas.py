import io
import os
import time
import zipfile
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.stats import chi2
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors
import streamlit as st

from config import database_defaults, database_id, db_config, genome_resource_path
from peaksig.colocalization_scope import (
    ANNOTATION_OVERLAP,
    GROUP_ONE_FACTOR,
    aggregate_matrix_by_annotation,
    apply_factor_annotation_scope,
    clean_track_name,
    prepare_grouped_factor_matrix,
    render_factor_annotation_scope,
    scope_signature,
)
from peaksig.ui_databases import render_database_selector
from peaksig.usage_metrics import UsageRun
from utils import (
    add_fdr_qvalues,
    build_enrichment_display_table,
    build_enrichment_output,
    enrichment_display_formatters,
    load_database_mapping,
    merge_track_metadata,
    run_peaksig,
)
from peaksig.engine import MatrixMode, MatrixResult, PeakSigEngine, matrix_to_dense
from peaksig.exceptions import InputValidationError
from peaksig.heatmap_sampling import (
    binary_overlap_counts,
    sample_heatmap_columns,
    select_cluster_display_loci,
    subset_heatmap_matrix,
)
from peaksig.heatmap_display import add_row_group_gaps, top_annotation_colors
from peaksig.heatmap_rendering import STATIC_HEATMAP_CELL_THRESHOLD, render_adaptive_heatmap
from peaksig.plot_styling import apply_black_plot_text
from peaksig.variant_inputs import (
    VariantInputError,
    limit_query_loci,
    normalize_uploaded_query,
    rsids_to_bed,
)
from peaksig.ui_grouping import (
    add_bordered_boxplot_points,
    available_grouping_columns,
    categorical_plot_height,
    find_column,
    is_single_observation_reference,
    render_grouping_annotation_filter,
    render_responsive_plotly_chart,
)
from peaksig.ui_shell import (
    create_refinement_panels,
    persistent_file_uploader,
    render_boxplot_controls,
    render_minimum_boxplot_samples,
    render_reference_filters,
    render_plotly_figure_downloads,
    render_runtime_notice,
)
from peaksig.example_workflows import (
    activate_example,
    example_text,
    render_example_banner,
    render_example_download,
)
from views.motif_analysis import (
    render_focused_motif_overlay,
)

try:
    import hdbscan

    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False


DBSNP_LOOKUP_PATH = Path(genome_resource_path("rsid_lookup", "hg38"))
CONTEXT_MAX_QUERY_LOCI = 200_000
CONTEXT_HEATMAP_MAX_LOCI = 200_000
CONTEXT_HEATMAP_MAX_CELLS = 50_000_000
CONTEXT_HEATMAP_COLUMN_FONT_SIZE = 16
CONTEXT_HEATMAP_TITLE_FONT_SIZE = 20
CONTEXT_HEATMAP_LEGEND_FONT_SIZE = 14
CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE = 15
CONTEXT_HEATMAP_LEGEND_MARKER_SIZE = 12
CONTEXT_DISTRIBUTION_FONT_SIZE = 18
CONTEXT_DISTRIBUTION_TICK_FONT_SIZE = 17
CONTEXT_DISTRIBUTION_AXIS_TITLE_FONT_SIZE = 19
SUPERVISED_TARGET_COLOR = "#C62828"
SUPERVISED_BACKGROUND_COLOR = "#1D3557"
SUPERVISED_NOT_SIGNIFICANT_COLOR = "#94A3B8"


def _add_supervised_significance_class(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign Target/BG/NS classes without a row-wise Python apply."""
    result = frame.copy()
    significant = pd.to_numeric(result["fdr"], errors="coerce").lt(0.05)
    difference = pd.to_numeric(result["diff_frac"], errors="coerce")
    result["Significance_Class"] = np.select(
        [significant & difference.gt(0), significant & difference.lt(0)],
        ["Significant in Target", "Significant in Background"],
        default="Not Significant",
    )
    return result


def _render_lazy_csv_download(
    frame: pd.DataFrame,
    *,
    cache_token: object,
    key_prefix: str,
    file_name: str,
    prepare_label: str,
    download_label: str,
    container=None,
) -> None:
    """Serialize large CSV exports only after an explicit user request."""
    host = container if container is not None else st
    cache_key = f"_peaksig_lazy_csv::{key_prefix}"
    cached = st.session_state.get(cache_key)
    if cached is not None and cached.get("token") != cache_token:
        st.session_state.pop(cache_key, None)
        cached = None
    if host.button(
        prepare_label,
        key=f"_peaksig_transient_widget::{key_prefix}_prepare",
        width="stretch",
    ):
        started = time.perf_counter()
        with st.spinner("Preparing the complete CSV export…"):
            cached = {
                "token": cache_token,
                "data": frame.to_csv(index=False).encode("utf-8"),
                "seconds": time.perf_counter() - started,
            }
        st.session_state[cache_key] = cached
    if cached is None:
        return
    host.download_button(
        download_label,
        data=cached["data"],
        file_name=file_name,
        mime="text/csv",
        key=f"_peaksig_transient_widget::{key_prefix}_download",
        on_click="ignore",
        width="stretch",
    )


def _render_lazy_group_bed_download(
    assignments: pd.DataFrame,
    *,
    locus_column: str,
    group_column: str,
    cache_token: object,
    key_prefix: str,
    file_name: str,
    expected_groups: tuple[str, ...] | None = None,
    container=None,
) -> None:
    """Prepare one three-column BED per locus group only when requested."""
    host = container if container is not None else st
    cache_key = f"_peaksig_lazy_beds::{key_prefix}"
    cached = st.session_state.get(cache_key)
    if cached is not None and cached.get("token") != cache_token:
        st.session_state.pop(cache_key, None)
        cached = None
    if host.button(
        "Prepare group BED files",
        key=f"_peaksig_transient_widget::{key_prefix}_prepare",
        width="stretch",
    ):
        started = time.perf_counter()
        archive = io.BytesIO()
        with st.spinner("Preparing grouped BED files…"):
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                group_names = list(expected_groups or tuple(
                    assignments[group_column].dropna().astype(str).drop_duplicates()
                ))
                for group_name in group_names:
                    group_frame = assignments[
                        assignments[group_column].astype(str) == str(group_name)
                    ]
                    coordinates = group_frame[locus_column].astype(str).str.extract(
                        r"^([^:]+):(\d+)-(\d+)$"
                    )
                    coordinates.columns = ["chrom", "start", "end"]
                    coordinates = coordinates.dropna().copy()
                    coordinates["chrom"] = coordinates["chrom"].map(
                        lambda value: value if str(value).startswith("chr") else f"chr{value}"
                    )
                    coordinates[["start", "end"]] = coordinates[["start", "end"]].astype(int)
                    safe_group = "_".join(str(group_name).strip().replace("/", "_").split())
                    bundle.writestr(
                        f"{safe_group or 'Unassigned'}.bed",
                        coordinates.to_csv(sep="\t", header=False, index=False),
                    )
        cached = {
            "token": cache_token,
            "data": archive.getvalue(),
            "seconds": time.perf_counter() - started,
        }
        st.session_state[cache_key] = cached
    if cached is None:
        return
    host.download_button(
        "📥 Download group BEDs (.ZIP)",
        data=cached["data"],
        file_name=file_name,
        mime="application/zip",
        key=f"_peaksig_transient_widget::{key_prefix}_download",
        on_click="ignore",
        width="stretch",
    )


def _style_context_distribution_figure(figure: go.Figure) -> go.Figure:
    """Match context distribution typography to enrichment plots."""
    figure.update_layout(
        font=dict(size=CONTEXT_DISTRIBUTION_FONT_SIZE),
        title_font=dict(size=CONTEXT_HEATMAP_TITLE_FONT_SIZE),
    )
    figure.update_xaxes(
        tickfont=dict(size=CONTEXT_DISTRIBUTION_TICK_FONT_SIZE),
        title_font=dict(size=CONTEXT_DISTRIBUTION_AXIS_TITLE_FONT_SIZE),
    )
    figure.update_yaxes(
        tickfont=dict(size=CONTEXT_DISTRIBUTION_TICK_FONT_SIZE),
        title_font=dict(size=CONTEXT_DISTRIBUTION_AXIS_TITLE_FONT_SIZE),
    )
    return figure


# =========================================================================
# HELPER FUNCTIONS & METADATA LOADER
# =========================================================================

@st.cache_data(show_spinner=False)
def get_cached_metadata_for_db(db_key: str, map_path: str) -> pd.DataFrame:
    """
    Loads mapping CSV and strictly filters by db_origin if applicable.
    Cleans column names of any whitespace to ensure all metadata options appear.
    """
    meta_df = load_database_mapping(map_path).reset_index()
    meta_df.columns = meta_df.columns.astype(str).str.strip()

    if "db_origin" in meta_df.columns:
        matching_rows = meta_df[meta_df["db_origin"] == db_key]
        if not matching_rows.empty:
            meta_df = matching_rows.copy()
    elif "Factor" in meta_df.columns and "ENCODE" in db_key:
        histone_regex = r"(?i)^h[1-4][a-z0-9]|histone"
        if "TF" in db_key:
            meta_df = meta_df[
                ~meta_df["Factor"].astype(str).str.contains(histone_regex, regex=True) &
                (meta_df["Factor"].astype(str).str.upper() != "ATAC")
            ].copy()
        elif "Histone" in db_key:
            meta_df = meta_df[meta_df["Factor"].astype(str).str.contains(histone_regex, regex=True)].copy()

    if "track_id" in meta_df.columns:
        meta_df = meta_df.drop_duplicates(subset=["track_id"]).copy()

    return meta_df


def _default_primary_grouping_index(
    columns: list[str],
    database_name: str,
    *,
    fallback: str = "Factor",
    prefer_organ: bool = False,
) -> int:
    """Choose a registry-aware biological grouping instead of a technical field."""
    if not columns:
        return 0
    by_normalized_name = {
        str(column).strip().casefold(): index for index, column in enumerate(columns)
    }
    configured = database_defaults(database_name).get("grouping_annotation")
    preferred = ["Organ"] if prefer_organ else []
    preferred.append(configured)
    if str(database_id(database_name) or "").startswith("encode_"):
        preferred.extend(["broad_organ", "Organ"])
    preferred.append(fallback)
    for candidate in preferred:
        normalized = str(candidate or "").strip().casefold()
        if normalized in by_normalized_name:
            return by_normalized_name[normalized]
    return 0


def _normalize_grouping_annotations(values, index) -> pd.Series:
    """Return comparable labels even when metadata contains strings and NaN values."""
    labels = pd.Series(values, index=index, dtype="string").str.strip()
    invalid = labels.str.casefold().isin({"", "nan", "none", "na", "null", "-"})
    return labels.mask(labels.isna() | invalid, "Unannotated").astype(str)


def run_peaksig_matrix_backend(
        db_path: str,
        bed_bytes: bytes,
) -> pd.DataFrame:
    """Compatibility wrapper preserving the tab's existing dense binary output."""
    return _context_binary_frame(PeakSigEngine().matrix(db_path, bed_bytes, MatrixMode.BINARY))


def _context_binary_frame(result: MatrixResult) -> pd.DataFrame:
    dense_df = matrix_to_dense(result).astype(np.uint8)
    if not dense_df.index.is_unique:
        dense_df = dense_df.groupby(level=0, sort=False).max()
    return dense_df


def filter_binary_matrix(dense_df: pd.DataFrame, drop_zero_rows: bool = True,
                         max_zero_pct: float = 0.95) -> pd.DataFrame:
    mat_filt = dense_df.copy()
    if drop_zero_rows:
        mat_filt = mat_filt[mat_filt.sum(axis=1) > 0]

    min_nonzero_fraction = 1.0 - max_zero_pct
    col_active_fraction = (mat_filt > 0).mean(axis=0)
    kept_tracks = col_active_fraction[col_active_fraction >= min_nonzero_fraction].index
    return mat_filt[kept_tracks]


def build_context_matrix_annotations(
        matrix_columns,
        metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Return one annotation row for every matrix column, in matrix order."""
    column_table = pd.DataFrame({
        "matrix_column_index": np.arange(len(matrix_columns), dtype=int),
        "track_name": pd.Index(matrix_columns).astype(str),
    })
    annotations = merge_track_metadata(column_table, metadata)
    annotations = annotations.sort_values("matrix_column_index", kind="stable").reset_index(drop=True)

    metadata_fields = [
        column for column in annotations.columns
        if column not in {"matrix_column_index", "track_name"}
    ]
    if metadata_fields:
        annotations.insert(
            2,
            "annotation_matched",
            annotations[metadata_fields].notna().any(axis=1),
        )
    else:
        annotations.insert(2, "annotation_matched", False)
    return annotations


def filter_context_matrix_reference_tracks(
        dense_df: pd.DataFrame,
        track_statistics: pd.DataFrame,
        metadata: pd.DataFrame,
        min_database_peaks: int,
        min_label_samples: int,
) -> pd.DataFrame:
    """Apply the shared reference-track filters to a context overlap matrix."""
    if dense_df.empty or dense_df.shape[1] == 0:
        return dense_df.copy()

    clean_pattern = r"(\.bed|\.narrowPeak|\.broadPeak|\.gz|\.se|\.pe).*$"
    eligible_stats = track_statistics.copy()
    if "track_bins_total" in eligible_stats.columns:
        eligible_stats = eligible_stats[
            eligible_stats["track_bins_total"].fillna(0) >= int(min_database_peaks)
        ]
    eligible_names = eligible_stats.get("track_name", pd.Series(dtype="string")).astype(str).str.strip()
    eligible_clean = set(eligible_names.str.replace(clean_pattern, "", regex=True))
    eligible_exact = set(eligible_names)

    kept_columns = [
        column for column in dense_df.columns
        if str(column).strip() in eligible_exact
        or pd.Series([column]).astype(str).str.strip().str.replace(clean_pattern, "", regex=True).iloc[0]
        in eligible_clean
    ]
    filtered = dense_df.loc[:, kept_columns].copy()
    if filtered.empty or int(min_label_samples) <= 1:
        return filtered

    annotations = build_context_matrix_annotations(filtered.columns, metadata)
    column_lookup = {str(column).lower(): column for column in annotations.columns}
    label_column = next(
        (
            column_lookup[candidate.lower()]
            for candidate in ("Factor", "cell_type", "cell_line", "ontology", "tissue", "track_name")
            if candidate.lower() in column_lookup
        ),
        "track_name",
    )
    label_counts = annotations.groupby(label_column, dropna=False)[label_column].transform("size")
    retained_names = set(
        annotations.loc[label_counts >= int(min_label_samples), "track_name"].astype(str)
    )
    return filtered.loc[:, [column for column in filtered.columns if str(column) in retained_names]].copy()


def _build_context_reference_matrix(
        db_path: str,
        bed_bytes: bytes,
        metadata: pd.DataFrame,
        min_database_peaks: int,
        min_label_samples: int,
) -> pd.DataFrame:
    result = PeakSigEngine().matrix(
        db_path, bed_bytes, MatrixMode.BINARY, include_track_stats=True
    )
    candidate_tracks = result.columns.loc[
        result.columns["is_candidate"].eq(1), ["track_name", "track_bins_total"]
    ]
    dense_df = _context_binary_frame(result)
    del result
    return filter_context_matrix_reference_tracks(
        dense_df, candidate_tracks, metadata, min_database_peaks, min_label_samples
    )


def build_context_matrix_download_bundle(
        matrix: pd.DataFrame,
        metadata: pd.DataFrame,
        database_name: str,
        raw_shape: tuple[int, int],
        drop_zero_rows: bool,
        max_zero_pct: float,
        sampling_notice: str | None = None,
) -> tuple[bytes, int]:
    """Create a compressed, reproducible matrix-and-annotation export."""
    annotations = build_context_matrix_annotations(matrix.columns, metadata)
    matched_count = int(annotations["annotation_matched"].sum())
    export_matrix = matrix.copy()
    export_matrix.index = export_matrix.index.astype(str)
    export_matrix.index.name = "locus_id"

    sampling_line = f"{sampling_notice}\n" if sampling_notice else ""
    readme = (
        "PeakSig Epigenetic Context Explorer export\n"
        "===========================================\n\n"
        f"Reference database: {database_name}\n"
        f"Full matrix before sparsity filtering: {raw_shape[0]} loci x {raw_shape[1]} tracks\n"
        f"Exported active matrix: {matrix.shape[0]} loci x {matrix.shape[1]} tracks\n"
        f"{sampling_line}"
        f"Drop inactive loci: {bool(drop_zero_rows)}\n"
        f"Maximum zero fraction per retained track: {float(max_zero_pct):.4f}\n"
        f"Annotation matches: {matched_count}/{len(annotations)} matrix columns\n\n"
        "Files\n"
        "-----\n"
        "overlap_matrix.tsv: rows are input loci, columns are reference tracks, and values are binary overlaps.\n"
        "sample_annotations.tsv: one row per matrix column in identical order. All available mapping fields are retained.\n"
        "For ENCODE databases these fields include the additional cell-context annotations such as Ontology, Organ, "
        "broad_organ, classification, organ_slims, cell_slims, cancer, and Sample_info when available.\n"
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        with archive.open("overlap_matrix.tsv", "w") as raw_handle:
            with io.TextIOWrapper(raw_handle, encoding="utf-8", newline="") as text_handle:
                export_matrix.to_csv(text_handle, sep="\t", index=True)
        with archive.open("sample_annotations.tsv", "w") as raw_handle:
            with io.TextIOWrapper(raw_handle, encoding="utf-8", newline="") as text_handle:
                annotations.to_csv(text_handle, sep="\t", index=False)
        archive.writestr("README.txt", readme)
    return buffer.getvalue(), matched_count


def run_gwas_specificity_test(
        dense_df: pd.DataFrame,
        meta_df: pd.DataFrame,
        target_tissues: list,
        background_mode: str = "All Other",
        specific_bg_tissues: list = None,
        tissue_col: str = "level_1_system"
) -> pd.DataFrame:
    clean_pat = r"(\.bed|\.narrowPeak|\.broadPeak|\.gz|\.se|\.pe).*$"
    meta_clean = meta_df.drop_duplicates(subset=["track_name"]).copy()
    meta_clean["clean_track"] = meta_clean["track_name"].astype(str).str.strip().str.replace(clean_pat, "", regex=True)
    meta_lookup = meta_clean.set_index("clean_track")[tissue_col].to_dict()

    exact_lookup = meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[tissue_col].to_dict()

    cleaned_cols = pd.Series(dense_df.columns).astype(str).str.strip().str.replace(clean_pat, "", regex=True)
    col_tissues = cleaned_cols.map(meta_lookup)

    col_tissues = col_tissues.fillna(pd.Series(dense_df.columns).map(exact_lookup))
    col_tissues.index = dense_df.columns

    g1_mask = col_tissues.isin(target_tissues).to_numpy()

    if "all other" in str(background_mode).lower():
        g2_mask = (~col_tissues.isin(target_tissues) & col_tissues.notna()).to_numpy()
    else:
        g2_mask = col_tissues.isin(specific_bg_tissues or []).to_numpy()

    n_g1 = int(np.sum(g1_mask))
    n_g2 = int(np.sum(g2_mask))

    if n_g1 == 0 or n_g2 == 0:
        return pd.DataFrame()

    mat_vals = dense_df.values > 0
    a = np.sum(mat_vals[:, g1_mask], axis=1, dtype=np.float64)
    c = np.sum(mat_vals[:, g2_mask], axis=1, dtype=np.float64)
    b = n_g1 - a
    d = n_g2 - c

    frac1 = a / n_g1
    frac2 = c / n_g2

    odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    log2_or = np.log2(odds_ratio)

    total = np.float64(n_g1 + n_g2)
    exp_a = ((a + b) * (a + c)) / total
    exp_b = ((a + b) * (b + d)) / total
    exp_c = ((c + d) * (a + c)) / total
    exp_d = ((c + d) * (b + d)) / total

    chi2_stat = (
            (np.abs(a - exp_a) - 0.5) ** 2 / np.maximum(exp_a, 1e-5) +
            (np.abs(b - exp_b) - 0.5) ** 2 / np.maximum(exp_b, 1e-5) +
            (np.abs(c - exp_c) - 0.5) ** 2 / np.maximum(exp_c, 1e-5) +
            (np.abs(d - exp_d) - 0.5) ** 2 / np.maximum(exp_d, 1e-5)
    )
    p_vals = chi2.sf(chi2_stat, df=1)

    _, fdr_vals, _, _ = multipletests(p_vals, method="fdr_bh")

    res_df = pd.DataFrame({
        "locus": dense_df.index,
        "hits_g1": a.astype(int),
        "total_g1": n_g1,
        "frac_g1": frac1,
        "hits_g2": c.astype(int),
        "total_g2": n_g2,
        "frac_g2": frac2,
        "diff_frac": frac1 - frac2,
        "odds_ratio": odds_ratio,
        "log2_or": log2_or,
        "p_value": p_vals,
        "fdr": fdr_vals,
        "neg_log10_fdr": -np.log10(np.clip(fdr_vals, 1e-300, 1.0))
    })

    return res_df


@st.cache_data(show_spinner=False)
def get_external_factor_matrix(
    db_key: str,
    ordered_loci: tuple,
    selected_factors: tuple,
    clean_pat: str = r"(\.bed|\.narrowPeak|\.broadPeak|\.gz|\.se|\.pe).*$",
    annotation_column: str = "",
    annotation_values: tuple = (),
    grouped_annotation: str = "",
    grouped_display: str = "",
) -> tuple:
    if db_key not in db_config or not selected_factors:
        return pd.DataFrame(), []

    db_path = db_config[db_key]["path"]
    meta_df = get_cached_metadata_for_db(db_key, db_config[db_key]["map"])

    fac_col = None
    for cand in ["Factor", "factor", "TF", "feature", "name"]:
        if cand in meta_df.columns:
            fac_col = cand
            break
    if not fac_col:
        fac_col = meta_df.columns[1] if len(meta_df.columns) > 1 else meta_df.columns[0]

    matched_meta = meta_df[meta_df[fac_col].astype(str).isin(selected_factors)].copy()
    requested_annotation = grouped_annotation or annotation_column
    actual_annotation = next(
        (
            column for column in matched_meta.columns
            if str(column).strip().lower() == str(requested_annotation).strip().lower()
        ),
        None,
    )
    if annotation_values:
        if actual_annotation is None:
            return pd.DataFrame(), []
        matched_meta = matched_meta[
            matched_meta[actual_annotation].astype("string").str.strip().isin(annotation_values)
        ].copy()
    if matched_meta.empty:
        return pd.DataFrame(), []

    bed_lines = [l.replace(":", "\t").replace("-", "\t") + "\n" for l in ordered_loci]
    bed_bytes = "".join(bed_lines).encode("utf-8")

    try:
        raw_mat = run_peaksig_matrix_backend(db_path=db_path, bed_bytes=bed_bytes)
    except Exception:
        return pd.DataFrame(), []

    meta_clean = matched_meta.copy()
    meta_clean["clean_track"] = meta_clean["track_name"].map(clean_track_name)
    clean_to_fac = meta_clean.set_index("clean_track")[fac_col].to_dict()
    exact_to_fac = matched_meta.set_index("track_name")[fac_col].to_dict()

    valid_cols = []
    col_factors = []
    for c in raw_mat.columns:
        c_clean = clean_track_name(c)
        fac = clean_to_fac.get(c_clean, exact_to_fac.get(c))
        if fac:
            valid_cols.append(c)
            col_factors.append(fac)

    if not valid_cols:
        return pd.DataFrame(), []

    sub_df = raw_mat.reindex(index=list(ordered_loci), columns=valid_cols).fillna(0).astype(int)
    if grouped_annotation:
        grouped_matrix, grouped_labels, _ = prepare_grouped_factor_matrix(
            sub_df,
            matched_meta,
            annotation_column=actual_annotation or grouped_annotation,
            display=grouped_display,
        )
        return grouped_matrix, grouped_labels
    return sub_df, col_factors


def generate_combined_landscape_with_mini_hm(
    main_mat_df: pd.DataFrame,
    main_col_groups: list,
    main_group_col_name: str,
    tf_sub_mat: pd.DataFrame,
    tf_col_factors: list,
    ordered_loci: list,
    selected_factors: list,
    heatmap_mode: str = "Track Overlap Rate (%)",
    row_clusters_or_classes: list = None,
    row_color_map: list = None,
    cluster_centers: list = None,
    title_suffix: str = "",
    motif_mat_df: pd.DataFrame | None = None,
    motif_display_mode: str = "Binary occurrence",
    main_matrix_mode: str = "binary",
    main_continuous_ceiling: float | None = None,
    tf_values_are_percent: bool = False,
    tf_column_groups: list | None = None,
    show_tf_top_annotation: bool = True,
    column_label_font_size: int | None = None,
    omit_static_hover: bool = False,
):
    n_rows = len(ordered_loci)
    main_cols = list(main_mat_df.columns)
    n_main_cols = len(main_cols)
    main_column_tick_size = int(column_label_font_size or 8)
    factor_column_tick_size = int(
        column_label_font_size or (10 if tf_values_are_percent else 30)
    )
    main_col_groups = _normalize_grouping_annotations(
        main_col_groups,
        main_cols,
    ).tolist()

    tf_series = pd.Series(tf_col_factors, index=tf_sub_mat.columns) if not tf_sub_mat.empty else pd.Series(dtype=object)
    n_tfs = len(selected_factors)
    make_hover = not (omit_static_hover and n_rows * (n_main_cols + n_tfs) > STATIC_HEATMAP_CELL_THRESHOLD)

    tf_hover_counts = []
    if tf_values_are_percent:
        agg_tf_vals = (
            tf_sub_mat.reindex(index=ordered_loci, columns=selected_factors)
            .fillna(0)
            .to_numpy(dtype=float)
        )
        if make_hover:
            tf_hover_counts = [["Aggregated by annotation"] * n_rows for _ in selected_factors]
    elif heatmap_mode == "Binary (≥1 Overlap)":
        agg_tf_vals = np.zeros((n_rows, n_tfs), dtype=int)
        for f_idx, f in enumerate(selected_factors):
            f_cols = tf_series[tf_series == f].index.tolist()
            if f_cols:
                hits = tf_sub_mat[f_cols].sum(axis=1)
                total_t = len(f_cols)
                agg_tf_vals[:, f_idx] = (hits > 0).astype(int).values
                if make_hover:
                    tf_hover_counts.append([f"{h}/{total_t}" for h in hits])
            elif make_hover:
                tf_hover_counts.append(["0/0"] * n_rows)
    else:
        agg_tf_vals = np.zeros((n_rows, n_tfs), dtype=float)
        for f_idx, f in enumerate(selected_factors):
            f_cols = tf_series[tf_series == f].index.tolist()
            if f_cols:
                hits = tf_sub_mat[f_cols].sum(axis=1)
                total_t = len(f_cols)
                agg_tf_vals[:, f_idx] = ((hits / total_t) * 100.0).values
                if make_hover:
                    tf_hover_counts.append([f"{h}/{total_t}" for h in hits])
            elif make_hover:
                tf_hover_counts.append(["0/0"] * n_rows)

    coordinate_labels = np.asarray(
        [str(locus) for locus in ordered_loci], dtype=object
    )
    customdata_tf = None
    if make_hover and n_tfs:
        customdata_tf = np.empty((n_rows, n_tfs, 2), dtype=object)
        customdata_tf[:, :, 0] = np.asarray(tf_hover_counts, dtype=object).T
        customdata_tf[:, :, 1] = coordinate_labels[:, None]

    uniq_main_grps = sorted(set(main_col_groups), key=str.casefold)
    n_mg = max(1, len(uniq_main_grps))
    mg_hex = top_annotation_colors(n_mg)
    mg_to_idx = {g: i for i, g in enumerate(uniq_main_grps)}
    col_group_indices = np.array([[mg_to_idx.get(g, 0) for g in main_col_groups]])

    main_top_colorscale = []
    for i, g_name in enumerate(uniq_main_grps):
        main_top_colorscale.extend([[i / n_mg, mg_hex[i]], [(i + 1) / n_mg, mg_hex[i]]])

    if tf_column_groups:
        tf_top_groups = _normalize_grouping_annotations(
            tf_column_groups,
            range(len(tf_column_groups)),
        ).tolist()
    else:
        tf_top_groups = [str(factor) for factor in selected_factors]
    unique_tf_groups = list(dict.fromkeys(tf_top_groups))
    show_tf_annotation_legend = bool(tf_column_groups) and not tf_values_are_percent
    n_tf_groups = max(1, len(unique_tf_groups))
    tf_hex = top_annotation_colors(n_tf_groups)
    tf_group_to_index = {group: index for index, group in enumerate(unique_tf_groups)}
    tf_top_indices = [tf_group_to_index.get(group, 0) for group in tf_top_groups]
    tf_top_colorscale = []
    for i in range(n_tf_groups):
        tf_top_colorscale.extend([
            [i / n_tf_groups, tf_hex[i]],
            [(i + 1) / n_tf_groups, tf_hex[i]],
        ])

    pct_gray_to_red = [
        [0.00, '#EAECEF'],
        [0.25, '#FCA5A5'],
        [0.50, '#EF4444'],
        [0.75, '#B91C1C'],
        [1.00, '#7F1D1D']
    ]

    bin_gray_to_red = [
        [0.0, '#EAECEF'],
        [0.5, '#EAECEF'],
        [0.5, '#E63946'],
        [1.0, '#E63946']
    ]

    motif_matrix = None
    if motif_mat_df is not None and not motif_mat_df.empty:
        motif_matrix = motif_mat_df.reindex(index=ordered_loci)
    has_motif = motif_matrix is not None and not motif_matrix.empty
    subplot_columns = 6 if has_motif else 4
    column_widths = [0.035, 0.515, 0.035, 0.19, 0.035, 0.19] if has_motif else [0.045, 0.605, 0.045, 0.305]

    fig = make_subplots(
        rows=2, cols=subplot_columns,
        row_heights=[0.035, 0.965],
        column_widths=column_widths,
        shared_yaxes=True,
        horizontal_spacing=0.018,
        vertical_spacing=0.012
    )

    # --- TOP ROW ---
    fig.add_trace(go.Heatmap(
        z=col_group_indices,
        x=list(range(n_main_cols)),
        y=[main_group_col_name],
        colorscale=main_top_colorscale,
        showscale=False,
        hoverinfo="skip"
    ), row=1, col=2)

    if show_tf_top_annotation:
        fig.add_trace(go.Heatmap(
            z=[tf_top_indices],
            x=selected_factors,
            y=["TF"],
            colorscale=tf_top_colorscale,
            showscale=False,
            hoverinfo="skip"
        ), row=1, col=4)

    if has_motif:
        n_motifs = len(motif_matrix.columns)
        motif_hex = top_annotation_colors(n_motifs)
        motif_top_colorscale = []
        for i in range(n_motifs):
            motif_top_colorscale.extend([
                [i / max(1, n_motifs), motif_hex[i]],
                [(i + 1) / max(1, n_motifs), motif_hex[i]],
            ])
        fig.add_trace(go.Heatmap(
            z=[list(range(n_motifs))],
            x=list(motif_matrix.columns),
            y=["Motif"],
            colorscale=motif_top_colorscale,
            showscale=False,
            hoverinfo="skip",
        ), row=1, col=6)

    # --- BOTTOM ROW ---
    row_idx_arr = np.array(row_clusters_or_classes).reshape(-1, 1)

    fig.add_trace(go.Heatmap(
        z=row_idx_arr,
        x=["Cluster"],
        y=list(range(n_rows)),
        colorscale=row_color_map,
        showscale=False,
        customdata=coordinate_labels[:, None],
        hovertemplate="<b>Coordinate:</b> %{customdata}<extra></extra>"
    ), row=2, col=1)

    fig.add_trace(go.Heatmap(
        z=row_idx_arr,
        x=["Cluster_TF"],
        y=list(range(n_rows)),
        colorscale=row_color_map,
        showscale=False,
        customdata=coordinate_labels[:, None],
        hovertemplate="<b>Coordinate:</b> %{customdata}<extra></extra>"
    ), row=2, col=3)

    if has_motif:
        fig.add_trace(go.Heatmap(
            z=row_idx_arr,
            x=["Cluster_Motif"],
            y=list(range(n_rows)),
            colorscale=row_color_map,
            showscale=False,
            customdata=coordinate_labels[:, None],
            hovertemplate="<b>Coordinate:</b> %{customdata}<extra></extra>",
        ), row=2, col=5)

    if cluster_centers:
        for item in cluster_centers:
            fig.add_annotation(
                row=2, col=1,
                x="Cluster", y=item['center'],
                text=f"<b>{item['text']}</b>",
                showarrow=False,
                font=dict(size=10, color="#FFFFFF" if item.get('cluster', 1) != 0 else "#222222"),
                xanchor="center", yanchor="middle"
            )
            if has_motif:
                fig.add_annotation(
                    row=2, col=5,
                    x="Cluster_Motif", y=item['center'],
                    text=f"<b>{item['text']}</b>",
                    showarrow=False,
                    font=dict(size=10, color="#FFFFFF" if item.get('cluster', 1) != 0 else "#222222"),
                    xanchor="center", yanchor="middle",
                )
            fig.add_annotation(
                row=2, col=3,
                x="Cluster_TF", y=item['center'],
                text=f"<b>{item['text']}</b>",
                showarrow=False,
                font=dict(size=10, color="#FFFFFF" if item.get('cluster', 1) != 0 else "#222222"),
                xanchor="center", yanchor="middle"
            )

    truncated_main_ticks = [f"{c[:10]}...{c[-6:]}" if len(c) > 18 else c for c in main_cols]
    continuous_main = str(main_matrix_mode).lower() == "continuous"
    main_colorscale = (
        "RdBu_r"
        if continuous_main
        else [[0.0, '#EAECEF'], [0.5, '#EAECEF'], [0.5, '#1B365D'], [1.0, '#1B365D']]
    )
    continuous_ceiling = None
    if continuous_main:
        continuous_ceiling = float(main_continuous_ceiling or 0.0)
        if not np.isfinite(continuous_ceiling) or continuous_ceiling <= 0:
            finite_values = main_mat_df.to_numpy(dtype=float)
            finite_values = finite_values[np.isfinite(finite_values)]
            continuous_ceiling = float(finite_values.max()) if finite_values.size else 1.0
        continuous_ceiling = max(continuous_ceiling, 1e-9)
    main_hover_value = "Signal" if continuous_main else "Overlap state"
    main_customdata = None
    if make_hover and n_main_cols:
        main_customdata = np.empty((n_rows, n_main_cols, 3), dtype=object)
        main_customdata[:, :, 0] = np.asarray(main_cols, dtype=object)[None, :]
        main_customdata[:, :, 1] = np.asarray(main_col_groups, dtype=object)[None, :]
        main_customdata[:, :, 2] = coordinate_labels[:, None]
    fig.add_trace(go.Heatmap(
        z=main_mat_df.values,
        x=list(range(n_main_cols)),
        y=list(range(n_rows)),
        colorscale=main_colorscale,
        zmin=0.0,
        zmid=(continuous_ceiling / 2.0) if continuous_main else None,
        zmax=continuous_ceiling if continuous_main else 1.0,
        showscale=False,
        customdata=main_customdata,
        hovertemplate=(
            "<b>Track:</b> %{customdata[0]}<br><b>Group:</b> %{customdata[1]}"
            "<br><b>Coordinate:</b> %{customdata[2]}"
            f"<br><b>Locus Rank:</b> %{{y}}<br><b>{main_hover_value}:</b> %{{z}}<extra></extra>"
        )
    ), row=2, col=2)

    tf_binary_colorbar = None
    if has_motif:
        tf_binary_colorbar = dict(
            title=dict(text="<b>TF overlap</b>", side="top", font=dict(color="#111111", size=12)),
            tickvals=[0, 1],
            ticktext=["Absent", "Present"],
            tickfont=dict(color="#111111", size=10),
            orientation="h",
            len=0.16,
            thickness=12,
            x=0.69,
            xanchor="left",
            y=-0.08,
            yanchor="top",
            outlinecolor="#CCCCCC",
            outlinewidth=1,
        )

    if heatmap_mode == "Binary (≥1 Overlap)":
        fig.add_trace(go.Heatmap(
            z=agg_tf_vals,
            x=selected_factors,
            y=list(range(n_rows)),
            colorscale=bin_gray_to_red,
            zmin=0, zmax=1,
            showscale=has_motif,
            colorbar=tf_binary_colorbar,
            customdata=customdata_tf,
            hovertemplate="<b>TF:</b> %{x}<br><b>Coordinate:</b> %{customdata[1]}<br><b>Locus Rank:</b> %{y}<br><b>Active Tracks:</b> %{customdata[0]}<br><b>Overlap state:</b> %{z} (≥1 hit)<extra></extra>"
        ), row=2, col=4)
    else:
        tf_percent_colorbar = (
            dict(
                title=dict(text="<b>TF overlap (%)</b>", side="top", font=dict(color="#111111", size=12)),
                tickfont=dict(color="#111111", size=10),
                orientation="h",
                len=0.16,
                thickness=12,
                x=0.69,
                xanchor="left",
                y=-0.08,
                yanchor="top",
                outlinecolor="#CCCCCC",
                outlinewidth=1,
            )
            if has_motif
            else dict(
                title=dict(text="<b>% Overlap</b>", font=dict(color="#111111", size=12)),
                tickfont=dict(color="#111111", size=11),
                len=0.6,
                x=1.02,
                outlinecolor="#CCCCCC",
                outlinewidth=1,
            )
        )
        fig.add_trace(go.Heatmap(
            z=agg_tf_vals,
            x=selected_factors,
            y=list(range(n_rows)),
            colorscale=pct_gray_to_red,
            zmin=0, zmax=100,
            colorbar=tf_percent_colorbar,
            customdata=customdata_tf,
            hovertemplate="<b>TF:</b> %{x}<br><b>Coordinate:</b> %{customdata[1]}<br><b>Locus Rank:</b> %{y}<br><b>Active Tracks:</b> %{customdata[0]}<br><b>Overlap Rate:</b> %{z:.1f}%<extra></extra>"
        ), row=2, col=4)

    # Add legend-only traces after the TF heatmap so they cannot force a
    # numeric axis before Plotly sees the categorical individual-track names.
    if show_tf_annotation_legend:
        for group, color in zip(unique_tf_groups, tf_hex):
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(symbol="square", size=10, color=color),
                    name=str(group),
                    legendgroup="tf_column_annotation",
                    showlegend=True,
                    hoverinfo="skip",
                ),
                row=2,
                col=4,
            )

    if has_motif:
        motif_values = motif_matrix.to_numpy(dtype=float)
        if motif_display_mode == "Binary occurrence":
            motif_colorscale = [[0.0, '#EAECEF'], [0.5, '#EAECEF'], [0.5, '#7C3AED'], [1.0, '#7C3AED']]
            motif_zmin, motif_zmax = 0, 1
            motif_color_title = "Occurrence"
            motif_hover = "<b>Motif:</b> %{x}<br><b>Locus Rank:</b> %{y}<br><b>Occurrence:</b> %{z}<extra></extra>"
        elif motif_display_mode == "Motif counts":
            motif_colorscale = "Purples"
            motif_zmin, motif_zmax = 0, None
            motif_color_title = "Count"
            motif_hover = "<b>Motif:</b> %{x}<br><b>Locus Rank:</b> %{y}<br><b>Count:</b> %{z}<extra></extra>"
        else:
            motif_colorscale = "Viridis"
            motif_zmin, motif_zmax = 0, 1
            motif_color_title = "Norm. score"
            motif_hover = "<b>Motif:</b> %{x}<br><b>Locus Rank:</b> %{y}<br><b>Normalized score:</b> %{z:.3f}<extra></extra>"
        motif_colorbar = dict(
            title=dict(text=f"<b>Motif {motif_color_title.lower()}</b>", side="top", font=dict(color="#111111", size=12)),
            tickfont=dict(color="#111111", size=10),
            orientation="h",
            len=0.16,
            thickness=12,
            x=0.87,
            xanchor="left",
            y=-0.08,
            yanchor="top",
            outlinecolor="#CCCCCC",
            outlinewidth=1,
        )
        if motif_display_mode == "Binary occurrence":
            motif_colorbar.update(
                tickvals=[0, 1],
                ticktext=["Absent", "Present"],
            )
        fig.add_trace(go.Heatmap(
            z=motif_values,
            x=list(motif_matrix.columns),
            y=list(range(n_rows)),
            colorscale=motif_colorscale,
            zmin=motif_zmin,
            zmax=motif_zmax,
            colorbar=motif_colorbar,
            customdata=np.repeat(
                coordinate_labels[:, None], len(motif_matrix.columns), axis=1
            ) if make_hover else None,
            hovertemplate=(
                motif_hover.replace(
                    "<b>Locus Rank:</b> %{y}",
                    "<b>Coordinate:</b> %{customdata}<br><b>Locus Rank:</b> %{y}",
                )
            ),
        ), row=2, col=6)

    bottom_axis_start = subplot_columns + 1
    add_row_group_gaps(
        fig,
        row_clusters_or_classes,
        axis_pairs=tuple(
            (bottom_axis_start + column - 1, bottom_axis_start + column - 1)
            for column in range(1, subplot_columns + 1)
        ),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>Co-localization Landscape, Focused TF Profile{' & Motif Profile' if has_motif else ''} ({title_suffix})</b>",
            font=dict(size=14, color="#111111")
        ),
        xaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
        xaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
        xaxis3=dict(showticklabels=False, showgrid=False, zeroline=False),
        xaxis4=dict(showticklabels=False, showgrid=False, zeroline=False),
        xaxis5=dict(showticklabels=False, fixedrange=True),
        xaxis6=dict(
            side='bottom', tickangle=-45, tickmode='array',
            tickvals=list(range(n_main_cols)), ticktext=truncated_main_ticks,
            showticklabels=n_main_cols <= 25,
            tickfont=dict(size=main_column_tick_size, color="#222222")
        ),
        xaxis7=dict(showticklabels=False, fixedrange=True),
        xaxis8=dict(
            side='bottom', tickangle=-25,
            showticklabels=n_tfs <= 25,
            tickfont=dict(size=factor_column_tick_size, color="#222222")
        ),
        yaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis3=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis4=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis5=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed'),
        yaxis6=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed', title=None),
        yaxis7=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed'),
        yaxis8=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed'),
        height=820 if has_motif else 720,
        margin=dict(l=40, t=70, b=170 if show_tf_annotation_legend else 150, r=150),
        showlegend=show_tf_annotation_legend,
        legend=dict(
            title="Grouping annotation",
            orientation="h",
            x=0.66,
            xanchor="left",
            y=-0.14,
            yanchor="top",
            font=dict(size=10),
        ),
        template="plotly_white",
        paper_bgcolor='white',
        plot_bgcolor='white'
    )

    for col in range(1, subplot_columns + 1):
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=col)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=col)
    for strip_col in range(1, subplot_columns + 1, 2):
        fig.update_xaxes(showticklabels=False, fixedrange=True, row=2, col=strip_col)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed', row=2, col=strip_col)
    fig.update_xaxes(
        side='bottom', tickangle=-45, tickmode='array',
        tickvals=list(range(n_main_cols)), ticktext=truncated_main_ticks,
        showticklabels=n_main_cols <= 25,
        tickfont=dict(size=main_column_tick_size, color="#222222"), row=2, col=2,
    )
    fig.update_yaxes(
        showticklabels=False, showgrid=False, zeroline=False, autorange='reversed',
        title=None, row=2, col=2,
    )
    fig.update_xaxes(
        side='bottom', tickangle=-25, showticklabels=n_tfs <= 25,
        tickfont=dict(size=factor_column_tick_size, color="#222222"),
        row=2, col=4,
    )
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed', row=2, col=4)
    if has_motif:
        fig.update_xaxes(
            side='bottom', tickangle=-25, showticklabels=len(motif_matrix.columns) <= 25,
            tickfont=dict(size=10, color="#222222"), row=2, col=6,
        )
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed', row=2, col=6)

    return fig


def generate_factor_overlap_by_group(
    *,
    tf_sub_mat: pd.DataFrame,
    tf_col_factors: list,
    selected_factors: list,
    row_groups: list,
    row_color_map: list,
    group_centers: list | None = None,
    group_title: str = "Cluster",
    values_are_percent: bool = False,
) -> go.Figure:
    """Summarize the percentage of loci overlapped by each factor per row group."""
    factor_series = (
        pd.Series(tf_col_factors, index=tf_sub_mat.columns)
        if not tf_sub_mat.empty
        else pd.Series(dtype="string")
    )
    group_values = np.asarray(row_groups)
    unique_groups = sorted(np.unique(group_values).tolist())
    center_labels = [
        str(item.get("text", f"{group_title} {index + 1}"))
        for index, item in enumerate(group_centers or [])
    ]

    figure = go.Figure()
    for group_index, group_value in enumerate(unique_groups):
        mask = group_values == group_value
        percentages = []
        for factor in selected_factors:
            factor_columns = factor_series[factor_series == factor].index.tolist()
            if factor_columns and mask.any():
                grouped_values = tf_sub_mat.loc[:, factor_columns].iloc[mask]
                if values_are_percent:
                    percentages.append(float(grouped_values.to_numpy(dtype=float).mean()))
                else:
                    present = grouped_values.sum(axis=1).to_numpy() > 0
                    percentages.append(float(present.mean() * 100.0))
            else:
                percentages.append(0.0)
        color_index = min(group_index * 2, max(0, len(row_color_map) - 1))
        color = row_color_map[color_index][1] if row_color_map else "#4C78A8"
        label = (
            center_labels[group_index]
            if group_index < len(center_labels)
            else f"{group_title} {group_index + 1}"
        )
        figure.add_trace(go.Bar(
            x=percentages,
            y=selected_factors,
            orientation="h",
            name=label,
            marker=dict(color=color, line=dict(color="#333333", width=0.5)),
            hovertemplate=(
                f"<b>{group_title}:</b> {label}<br><b>Factor:</b> %{{y}}"
                "<br><b>Overlapping loci:</b> %{x:.1f}%<extra></extra>"
            ),
        ))
    figure.update_layout(
        title=dict(text="<b>Factor overlap across row groups</b>", font=dict(size=15)),
        barmode="group",
        xaxis=dict(
            title="Mean track overlap (%)" if values_are_percent else "Loci with factor overlap (%)",
            range=[0, 100],
            side="top",
        ),
        yaxis=dict(
            title="Annotation category" if values_are_percent else "Factor",
            autorange="reversed",
            tickfont=dict(size=18),
        ),
        height=max(360, 150 + len(selected_factors) * 58),
        margin=dict(l=150, r=220, t=80, b=35),
        legend=dict(x=1.02, xanchor="left", y=1.0, yanchor="top", title=group_title),
        template="plotly_white",
    )
    return figure


def _rank_focused_factors(
    results: pd.DataFrame,
    metric_column: str,
    *,
    category: str | None = "Significant in Target",
    min_samples: int = 1,
) -> list[str]:
    """Median-rank factors for the focused landscape from one statistical group."""
    if results is None or results.empty or metric_column not in results.columns:
        return []

    ranked_source = results.copy()
    if category is not None:
        if "Category" not in ranked_source.columns:
            return []
        ranked_source = ranked_source[ranked_source["Category"] == category].copy()

    label_column = "Factor" if "Factor" in ranked_source.columns else "track_name"
    if label_column not in ranked_source.columns or ranked_source.empty:
        return []

    labels = ranked_source[label_column].astype("string").str.strip()
    invalid = labels.str.lower().isin({"", "none", "unknown", "nan", "na", "null", "-", "unannotated"})
    ranked_source[label_column] = labels.mask(invalid)
    ranked_source[metric_column] = pd.to_numeric(ranked_source[metric_column], errors="coerce")
    ranked_source = ranked_source.dropna(subset=[label_column, metric_column])
    if ranked_source.empty:
        return []

    if "track_id" in ranked_source.columns:
        sample_counts = ranked_source.groupby(label_column, observed=True)["track_id"].transform("count")
    else:
        sample_counts = ranked_source.groupby(label_column, observed=True)[label_column].transform("size")
    ranked_source = ranked_source[sample_counts >= max(1, int(min_samples))]
    if ranked_source.empty:
        return []

    medians = ranked_source.groupby(label_column, observed=True)[metric_column].median()
    return medians.sort_values(ascending=False, kind="mergesort").index.astype(str).tolist()


# =========================================================================
# STREAMLIT TAB 8 UI RENDERING
# =========================================================================

def _render_context_annotation_refinement(
    frame, *, factor, grouping, filter_key, boxplot_key, metric_key, dot_size_key,
):
    if grouping == "None (General Enrichment)" or factor != "ALL Factors":
        dot_size_key = None
    annotation_panel, plot_col = create_refinement_panels(
        key_prefix=boxplot_key, show_annotation_filters=bool(available_grouping_columns(frame)),
    )
    selected_filter = None
    if annotation_panel is not None:
        with annotation_panel:
            selected_filter = render_grouping_annotation_filter(
                frame, key_prefix=filter_key, factor_value=factor,
            )
    with plot_col:
        metric, metric_column = render_boxplot_controls(
            key_prefix=boxplot_key, metric_key=metric_key,
            expander_key=f"{boxplot_key}_plot_settings", dot_size_key=dot_size_key,
        )
    dot_metric = st.session_state[dot_size_key] if dot_size_key else "Enrichment Score"
    return selected_filter, metric, metric_column, dot_metric


def render_tab8(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🧬 Epigenetic Context Explorer")
            st.info(
                "Profiles user-supplied genomic regions across epigenetic reference databases. "
                "All downstream analytical sections operate independently."
            )

        state_defaults = {
            't8_raw_dense_matrix': None,
            't8_filtered_base_matrix': None,
            't8_matrix_filter_settings': None,
            't8_matrix_download_bundle': None,
            't8_active_db': None,
            't8_executed': False,
            't8_cluster_df': None,
            't8_heatmap_fig': None,
            't8_mat_active': None,
            't8_cluster_method_info': None,
            't8_enrich_res': None,
            't8_active_enrich_db': None,
            't8_fisher_res': None,
            't8_sec2_enrich_res': None,
            't8_sec2_active_db': None,
            't8_available_tissues': None,
            't8_tissue_col_prev': None,
            't8_ordered_samples': None,
            't8_s1_expander_open': True,
            't8_s2_expander_open': True,
            't8_query_variant_table': None,
            't8_query_input_summary': None,
            't8_query_sampling_notice': None,
            't8_query_input_format': None,
            't8_supervised_revision': 0,
            't8_supervised_order_cache': None,
            't8_supervised_matrix_cache': None,
            't8_supervised_distribution_cache': None,
            't8_supervised_timings': {},
            't8_s2_coloc_applied_config': None,
        }
        for k, v in state_defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        # =====================================================================
        # STEP 1: REFERENCE DATABASE, MATRIX SPARSITY & BED INPUT
        # =====================================================================
        input_col, database_col = st.columns(2)
        with input_col:
            with st.container(border=True, gap="xsmall"):
                query_title_col, bed_example_col, rsid_example_col = st.columns(
                    [2.5, 1.15, 1.15], vertical_alignment="center"
                )
                query_title_col.markdown("#### Query regions")
                common_context_example_state = {
                    "t8_db_select_context": "All",
                    "t8_db_select_assay": "All",
                    "t8_db_select": "ENCODE Histone",
                    "t8_analysis_workflow": "Supervised two-group specificity",
                    "t8_s2_factor_filter": "H3K27ac",
                    "t8_s2_meta_col_v2::ENCODE Histone::H3K27ac": "Organ",
                    "t8_group1_select": [
                        "prostate gland",
                        "epithelium,prostate gland",
                    ],
                    "t8_bg_mode": "All Other",
                    "t8_heatmap_min_overlaps": 1,
                    "t8_sec2_enrich_db_choice_context": "All",
                    "t8_sec2_enrich_db_choice_assay": "All",
                    "t8_sec2_enrich_db_choice": "Cistrome Tranfac",
                    "t8_executed": False,
                }
                context_example_clear_keys = (
                    "t8_raw_dense_matrix",
                    "t8_filtered_base_matrix",
                    "t8_fisher_res",
                    "t8_sec2_enrich_res",
                    "t8_query_variant_table",
                    "t8_query_input_summary",
                    "t8_query_sampling_notice",
                    "t8_query_input_format",
                )
                context_example_pending_keys = (
                    "t8_example_pending_build",
                    "t8_example_pending_fisher",
                    "t8_example_pending_group_enrich",
                )
                common_context_highlights = (
                    "t8_query_input_type",
                    "t8_db_select_context",
                    "t8_db_select_assay",
                    "t8_db_select",
                    "t8_analysis_workflow",
                    "t8_s2_factor_filter",
                    "t8_s2_meta_col_v2::ENCODE Histone::H3K27ac",
                    "t8_group1_select",
                    "t8_bg_mode",
                    "t8_heatmap_min_overlaps",
                    "t8_sec2_enrich_db_choice_context",
                    "t8_sec2_enrich_db_choice_assay",
                    "t8_sec2_enrich_db_choice",
                )
                bed_example_col.button(
                    "🧪 BED example",
                    key="t8_example_btn",
                    width="stretch",
                    on_click=activate_example,
                    args=("context_prostate",),
                    kwargs={
                        "description_key": "t8_example_id",
                        "upload_key": "t8_bed_file",
                        "state_values": {
                            **common_context_example_state,
                            "t8_query_input_type": "Genomic coordinate file",
                            "t8_rsid_text": "",
                        },
                        "clear_keys": context_example_clear_keys,
                        "clear_prefixes": (
                            "t8_s2_meta_col::",
                            "t8_s2_meta_col_v2::",
                        ),
                        "clear_upload_keys": ("t8_rsid_file",),
                        "pending_keys": context_example_pending_keys,
                        "highlight_keys": (
                            "t8_bed_file",
                            *common_context_highlights,
                        ),
                    },
                )
                rsid_example_col.button(
                    "🧬 rsID example",
                    key="t8_rsid_example_btn",
                    width="stretch",
                    on_click=activate_example,
                    args=("context_prostate_rsids",),
                    kwargs={
                        "description_key": "t8_example_id",
                        "state_values": {
                            **common_context_example_state,
                            "t8_query_input_type": "dbSNP rsIDs",
                            "t8_rsid_text": example_text("context_prostate_rsids"),
                            "t8_rsid_upstream_bp": 25,
                            "t8_rsid_downstream_bp": 25,
                        },
                        "clear_keys": context_example_clear_keys,
                        "clear_prefixes": (
                            "t8_s2_meta_col::",
                            "t8_s2_meta_col_v2::",
                        ),
                        "clear_upload_keys": ("t8_bed_file", "t8_rsid_file"),
                        "pending_keys": context_example_pending_keys,
                        "highlight_keys": (
                            "t8_rsid_text",
                            "t8_rsid_upstream_bp",
                            "t8_rsid_downstream_bp",
                            *common_context_highlights,
                        ),
                    },
                )
                bed_download_col, rsid_download_col = st.columns(2)
                with bed_download_col:
                    render_example_download(
                        "context_prostate", label="Download BED example"
                    )
                with rsid_download_col:
                    render_example_download(
                        "context_prostate_rsids", label="Download rsID example"
                    )
                query_input_type = st.radio(
                    "Query input type",
                    ["Genomic coordinate file", "dbSNP rsIDs"],
                    horizontal=True,
                    key="t8_query_input_type",
                    help=(
                        "Upload BED-like or VCF coordinates directly, or resolve dbSNP rsIDs "
                        "with the bundled hg38 dbSNP lookup."
                    ),
                )
                uploaded_bed = None
                uploaded_rsids = None
                pasted_rsids = ""
                rsid_upstream_bp = 25
                rsid_downstream_bp = 25
                if query_input_type == "Genomic coordinate file":
                    uploaded_bed = persistent_file_uploader(
                        "Upload BED/narrowPeak/broadPeak/VCF (hg38):",
                        type=["bed", "narrowPeak", "broadPeak", "tsv", "txt", "vcf", "gz"],
                        key="t8_bed_file",
                        help=(
                            "BED-like files may contain one-base intervals (end = start + 1). "
                            "VCF coordinates are treated as hg38 and converted from 1-based POS; PeakSig does not filter VCF records."
                        ),
                    )
                else:
                    uploaded_rsids = persistent_file_uploader(
                        "Upload dbSNP rsID list",
                        type=["txt", "tsv", "csv"],
                        key="t8_rsid_file",
                        help=(
                            "Upload a text, TSV, or CSV file containing rsIDs. Values may be "
                            "separated by lines, spaces, commas, or semicolons."
                        ),
                    )
                    pasted_rsids = st.text_area(
                        "Or paste dbSNP rsIDs",
                        key="t8_rsid_text",
                        height=110,
                        placeholder="rs775809821\nrs978760828",
                        help="Paste one or more rsIDs. Numeric IDs without the rs prefix are also accepted.",
                    )
                    with st.expander("Expand resolved rsID intervals", expanded=True):
                        upstream_col, downstream_col = st.columns(2)
                        upstream_default = (
                            {} if "t8_rsid_upstream_bp" in st.session_state else {"value": 25}
                        )
                        downstream_default = (
                            {} if "t8_rsid_downstream_bp" in st.session_state else {"value": 25}
                        )
                        rsid_upstream_bp = int(
                            upstream_col.number_input(
                                "Upstream of start (bp)",
                                min_value=0,
                                max_value=100000,
                                step=5,
                                key="t8_rsid_upstream_bp",
                                help="Subtract this many bases from each resolved dbSNP start coordinate.",
                                **upstream_default,
                            )
                        )
                        rsid_downstream_bp = int(
                            downstream_col.number_input(
                                "Downstream of end (bp)",
                                min_value=0,
                                max_value=100000,
                                step=5,
                                key="t8_rsid_downstream_bp",
                                help="Add this many bases after each resolved dbSNP end coordinate.",
                                **downstream_default,
                            )
                        )
                    st.caption(
                        "rsIDs are resolved against dbSNP build 151 hg38 coordinates. The original "
                        "variant span is retained, including deletion length, before expansion."
                    )
                sampling_seed = None
                large_inputs_col, sparsity_col = st.columns(2, gap="small")
                with large_inputs_col.expander(f"Large inputs · {CONTEXT_MAX_QUERY_LOCI:,}-locus limit"):
                    if st.checkbox(
                        "Subsample larger inputs",
                        key="t8_subsample_large_input",
                        help="Randomly select input intervals without replacement before building the matrix.",
                    ):
                        seed_default = {} if "t8_subsample_seed" in st.session_state else {"value": 42}
                        sampling_seed = int(st.number_input(
                            "Subsampling seed",
                            min_value=0,
                            max_value=2**32 - 1,
                            step=1,
                            key="t8_subsample_seed",
                            help="Use the same seed and input file to reproduce the subset.",
                            **seed_default,
                        ))
                with sparsity_col.expander("Matrix sparsity", key="t8_sparsity_options"):
                    drop_zeros = st.checkbox(
                        "Drop inactive loci",
                        value=True,
                        key="t8_drop_zeros",
                        help="Remove loci with no overlap in any reference track passing the collection filters.",
                    )
                    max_zero_pct = st.slider(
                        "Track sparsity cutoff",
                        min_value=50,
                        max_value=100,
                        value=95,
                        step=1,
                        help="Maximum percentage of zero-valued loci allowed in a retained track.",
                        key="t8_max_zero_pct",
                    ) / 100.0

                build_col, reset_col = st.columns(2, gap="small")
                submit_build = build_col.button(
                    "🔨 Ingest & Build Matrix",
                    type="primary",
                    key="t8_btn_run",
                    width="stretch",
                )
                reset_t8 = reset_col.button(
                    "🗑️ Reset All Analyses",
                    key="t8_reset_btn",
                    width="stretch",
                )
                matrix_export_host_t8 = st.container(gap="xsmall")
            render_example_banner("t8_example_id")

        with database_col:
            with st.container(border=True):
                st.markdown("#### Reference collection")
                db_keys = list(db_config.keys())
                histone_default = next(
                    (database_name for database_name in db_keys if "histone" in database_name.lower()),
                    db_keys[0],
                )
                selected_db_key = render_database_selector(
                    "Reference database",
                    key="t8_db_select",
                    database_config=db_config,
                    default_database=histone_default,
                )
                db_entry = db_config[selected_db_key]
                min_db_peaks_t8, min_ref_samples_t8 = render_reference_filters(
                    key_prefix="t8_reference",
                    database_name=selected_db_key,
                )

        if reset_t8:
            for k, v in state_defaults.items():
                st.session_state[k] = v
            for key in list(st.session_state):
                if key.startswith((
                    "t8_motif_",
                    "t8_s1_motif_",
                    "t8_s2_motif_",
                    "t8_s1_meta_col_v2::",
                    "t8_s2_meta_col_v2::",
                )):
                    del st.session_state[key]
            st.session_state.pop("t8_example_id", None)
            st.session_state.pop("t8_example_pending_build", None)
            st.session_state.pop("t8_example_pending_fisher", None)
            st.session_state.pop("t8_example_pending_group_enrich", None)
            st.session_state.pop("t8_subsample_large_input", None)
            st.session_state.pop("t8_subsample_seed", None)
            st.rerun()

        if submit_build or st.session_state.pop("t8_example_pending_build", False):
            if query_input_type == "Genomic coordinate file" and not uploaded_bed:
                st.error("⚠️ Please upload an hg38 BED-like or VCF query file.")
                return
            if (
                query_input_type == "dbSNP rsIDs"
                and not uploaded_rsids
                and not pasted_rsids.strip()
            ):
                st.error("⚠️ Please upload or paste at least one dbSNP rsID.")
                return

            pending_variant_table = None
            pending_summary = None
            pending_source_format = None
            sampling_notice = None
            try:
                if query_input_type == "dbSNP rsIDs":
                    rsid_sources = [pasted_rsids]
                    if uploaded_rsids:
                        try:
                            rsid_sources.append(uploaded_rsids.getvalue().decode("utf-8-sig"))
                        except UnicodeDecodeError as exc:
                            raise VariantInputError(
                                "The uploaded rsID list must be a UTF-8 text, TSV, or CSV file."
                            ) from exc
                    normalized_query = rsids_to_bed(
                        "\n".join(rsid_sources),
                        DBSNP_LOOKUP_PATH,
                        upstream_bp=rsid_upstream_bp,
                        downstream_bp=rsid_downstream_bp,
                    )
                else:
                    normalized_query = normalize_uploaded_query(
                        uploaded_bed.name, uploaded_bed.getvalue()
                    )
                normalized_query, original_loci = limit_query_loci(
                    normalized_query, CONTEXT_MAX_QUERY_LOCI, seed=sampling_seed
                )
                if original_loci > CONTEXT_MAX_QUERY_LOCI:
                    sampling_notice = (
                        f"Randomly subsampled {CONTEXT_MAX_QUERY_LOCI:,} of {original_loci:,} "
                        f"input interval rows (seed {sampling_seed}). Results describe this subset."
                    )
                bed_bytes = normalized_query.bed_bytes
                if normalized_query.records:
                    pending_variant_table = pd.DataFrame(normalized_query.records)
                pending_source_format = normalized_query.source_format
                if normalized_query.source_format == "VCF":
                    pending_summary = (
                        f"Ingested {len(normalized_query.records):,} VCF records as hg38 intervals."
                    )
                elif normalized_query.source_format == "dbSNP rsIDs":
                    pending_summary = (
                        f"Resolved {len(normalized_query.records):,} dbSNP coordinate records and "
                        f"expanded them by {rsid_upstream_bp:,} bp upstream and "
                        f"{rsid_downstream_bp:,} bp downstream."
                    )
                else:
                    pending_summary = "Ingested the uploaded hg38 coordinate file."
                if normalized_query.warning:
                    st.warning(normalized_query.warning)
            except (VariantInputError, InputValidationError) as exc:
                st.error(f"⚠️ Query input error: {exc}")
                return

            with st.spinner("Building the binary overlap matrix and filtering reference tracks..."):
                try:
                    matrix_metadata = get_cached_metadata_for_db(
                        selected_db_key,
                        db_entry["map"],
                    )
                    raw_dense_df = _build_context_reference_matrix(
                        db_entry["path"],
                        bed_bytes,
                        matrix_metadata,
                        min_database_peaks=min_db_peaks_t8,
                        min_label_samples=min_ref_samples_t8,
                    )
                    if raw_dense_df.shape[1] == 0:
                        st.warning(
                            "No reference tracks passed the database peak-count and label-size filters."
                        )
                        return

                    filtered_base_mat = filter_binary_matrix(
                        raw_dense_df,
                        drop_zero_rows=drop_zeros,
                        max_zero_pct=max_zero_pct
                    )

                    st.session_state["t8_raw_dense_matrix"] = raw_dense_df
                    st.session_state["t8_filtered_base_matrix"] = filtered_base_mat
                    st.session_state["t8_matrix_filter_settings"] = {
                        "drop_zero_rows": bool(drop_zeros),
                        "max_zero_pct": float(max_zero_pct),
                        "min_database_peaks": int(min_db_peaks_t8),
                        "min_label_samples": int(min_ref_samples_t8),
                    }
                    st.session_state["t8_matrix_download_bundle"] = None
                    st.session_state["t8_active_db"] = selected_db_key
                    st.session_state["t8_executed"] = True
                    st.session_state["t8_cluster_df"] = None
                    st.session_state["t8_heatmap_fig"] = None
                    st.session_state["t8_mat_active"] = None
                    st.session_state["t8_enrich_res"] = None
                    st.session_state["t8_fisher_res"] = None
                    st.session_state["t8_sec2_enrich_res"] = None
                    st.session_state["t8_supervised_revision"] += 1
                    st.session_state["t8_supervised_order_cache"] = None
                    st.session_state["t8_supervised_matrix_cache"] = None
                    st.session_state["t8_supervised_distribution_cache"] = None
                    st.session_state["t8_supervised_timings"] = {}
                    st.session_state["t8_s2_coloc_applied_config"] = None
                    st.session_state["t8_available_tissues"] = None
                    st.session_state['t8_ordered_samples'] = None
                    st.session_state["t8_query_variant_table"] = pending_variant_table
                    st.session_state["t8_query_input_summary"] = pending_summary
                    st.session_state["t8_query_sampling_notice"] = sampling_notice
                    st.session_state["t8_query_input_format"] = pending_source_format
                    for motif_result_key in list(st.session_state):
                        if motif_result_key.startswith(("t8_motif_", "t8_s1_motif_", "t8_s2_motif_")):
                            st.session_state.pop(motif_result_key, None)

                    st.success(
                        f"✅ Built overlap matrix: **{raw_dense_df.shape[0]:,} loci** across **{raw_dense_df.shape[1]:,} tracks** "
                        f"(Active post-sparsity: **{filtered_base_mat.shape[0]:,} loci** × **{filtered_base_mat.shape[1]:,} tracks**)."
                    )
                except Exception as e:
                    st.error(f"🚨 Execution Error: {str(e)}")
                    return

        query_input_summary = st.session_state.get("t8_query_input_summary")
        if query_input_summary:
            st.info(query_input_summary)
        sampling_notice = st.session_state.get("t8_query_sampling_notice")
        if sampling_notice:
            st.warning(sampling_notice)
        query_variant_table = st.session_state.get("t8_query_variant_table")
        if query_variant_table is not None:
            coordinate_expander_label = (
                "Resolved dbSNP coordinates"
                if st.session_state.get("t8_query_input_format") == "dbSNP rsIDs"
                else "Converted VCF coordinates"
            )
            with st.expander(coordinate_expander_label, expanded=False):
                st.dataframe(query_variant_table, hide_index=True, width="stretch")

        if not st.session_state.get("t8_executed", False) or st.session_state.get("t8_filtered_base_matrix") is None:
            st.caption("Awaiting query execution.")
            return

        active_db_key = st.session_state["t8_active_db"]
        mat_base = st.session_state["t8_filtered_base_matrix"]
        # Older sessions and user-supplied BED files may still contain the
        # same coordinate more than once. Collapse duplicate locus rows before
        # any statistical ordering or heatmap reindexing.
        if not mat_base.index.is_unique:
            mat_base = mat_base.groupby(level=0, sort=False).max()
            st.session_state["t8_filtered_base_matrix"] = mat_base
        meta_df = get_cached_metadata_for_db(active_db_key, db_config[active_db_key]["map"])

        if not st.session_state.get("t8_executed"):
            render_runtime_notice()

        prepared_bundle = st.session_state.get("t8_matrix_download_bundle")
        prepare_label = (
            "🔄 Rebuild Matrix + Annotations"
            if prepared_bundle is not None
            else "📦 Prepare Matrix + Annotations"
        )
        prepare_download = matrix_export_host_t8.button(
            prepare_label,
            key="t8_prepare_matrix_annotations",
            help="Creates the compressed matrix and annotation files only when requested.",
            width="stretch",
        )
        if prepare_download:
            raw_matrix = st.session_state.get("t8_raw_dense_matrix")
            raw_shape = tuple(raw_matrix.shape) if raw_matrix is not None else tuple(mat_base.shape)
            filter_settings = st.session_state.get("t8_matrix_filter_settings") or {
                "drop_zero_rows": bool(drop_zeros),
                "max_zero_pct": float(max_zero_pct),
            }
            with matrix_export_host_t8, st.spinner("Preparing compressed matrix and annotations..."):
                bundle_bytes, matched_annotations = build_context_matrix_download_bundle(
                    mat_base,
                    meta_df,
                    active_db_key,
                    raw_shape,
                    bool(filter_settings["drop_zero_rows"]),
                    float(filter_settings["max_zero_pct"]),
                    sampling_notice=sampling_notice,
                )
            safe_db_name = "".join(
                character.lower() if character.isalnum() else "_"
                for character in str(active_db_key)
            ).strip("_")
            prepared_bundle = {
                "data": bundle_bytes,
                "file_name": f"peaksig_context_{safe_db_name or 'matrix'}.zip",
                "matched_annotations": matched_annotations,
                "track_count": int(mat_base.shape[1]),
            }
            st.session_state["t8_matrix_download_bundle"] = prepared_bundle

        if prepared_bundle is None:
            matrix_export_host_t8.caption("Export files are created only when you request them.")
        else:
            matrix_export_host_t8.download_button(
                "⬇️ Download Prepared ZIP",
                data=prepared_bundle["data"],
                file_name=prepared_bundle["file_name"],
                mime="application/zip",
                key="t8_download_matrix_annotations",
                help="Downloads the active post-sparsity matrix and column-aligned reference sample annotations.",
                on_click="ignore",
                width="stretch",
            )
            matrix_export_host_t8.caption(
                "Annotations matched for "
                f"{prepared_bundle['matched_annotations']:,}/{prepared_bundle['track_count']:,} active tracks."
            )

        # Dynamically discover all metadata grouping columns from meta_df
        technical_cols = {"track_id", "track_name", "db_origin", "clean_track"}
        candidate_meta_cols = [c for c in meta_df.columns if c not in technical_cols]
        if not candidate_meta_cols:
            candidate_meta_cols = ["Factor"] if "Factor" in meta_df.columns else [meta_df.columns[0]]

        clean_pat = r"(\.bed|\.narrowPeak|\.broadPeak|\.gz|\.se|\.pe).*$"

        st.divider()

        if st.session_state.get("t8_analysis_workflow") == "Motif analysis":
            st.session_state["t8_analysis_workflow"] = "Unsupervised clustering & landscape"

        analysis_workflow = st.selectbox(
            "Analysis workflow",
            options=[
                "Unsupervised clustering & landscape",
                "Supervised two-group specificity",
            ],
            index=0,
            key="t8_analysis_workflow",
            help="Choose one analysis workflow to display. Unsupervised discovery is the default.",
        )

        def render_heatmap_display_limits():
            """Render heatmap-only limits beside the active workflow filters."""
            st.markdown("##### Heatmap display limits")
            hm_c1, hm_c2 = st.columns(2)
            heatmap_min_overlaps_value = hm_c1.number_input(
                "Minimum overlaps per locus",
                min_value=0,
                value=5,
                step=1,
                key="t8_heatmap_min_overlaps",
                help="Only the plotted heatmap is filtered; analysis results and downloads remain complete.",
            )
            heatmap_max_rows_value = hm_c2.number_input(
                "Maximum loci shown",
                min_value=50,
                max_value=CONTEXT_HEATMAP_MAX_LOCI,
                value=20000,
                step=50,
                key="t8_heatmap_max_rows",
                help=(
                    "Display up to 200,000 loci without changing analysis results. For an unsupervised "
                    "K-means landscape, extra loci can be assigned to existing clusters just for display. "
                    "Dynamic Tree Cut displays only loci included in the hierarchical fit."
                ),
            )
            heatmap_max_columns_value = hm_c1.number_input(
                "Maximum tracks shown",
                min_value=10,
                max_value=10000,
                value=10000,
                step=10,
                key="t8_heatmap_max_columns",
                help="Upper limit on plotted tracks. Very large landscapes may sample additional tracks to keep memory bounded.",
            )
            heatmap_column_strategy_value = hm_c2.selectbox(
                "Track sampling",
                options=["Preserve group ratios", "Balance groups equally"],
                index=0,
                key="t8_heatmap_column_strategy",
                help="Used only when the heatmap exceeds the maximum track limit.",
            )
            return (
                heatmap_min_overlaps_value,
                heatmap_max_rows_value,
                heatmap_max_columns_value,
                heatmap_column_strategy_value,
            )

        # =====================================================================
        # SECTION I EXPANDER: UNSUPERVISED DISCOVERY
        # =====================================================================
        if analysis_workflow == "Unsupervised clustering & landscape":
            st.caption(
                "Loci (rows) are clustered without prior labels based purely on "
                "co-localization profiles across tracks."
            )
            filter_panel_s1, display_panel_s1 = st.columns(2, vertical_alignment="top")
            with filter_panel_s1:
                with st.container(border=True):
                    st.markdown("##### Annotation & Factor Filtering")
                    if "Factor" in meta_df.columns:
                        retained_track_names_s1 = set(mat_base.columns)
                        meta_retained_s1 = meta_df[meta_df["track_name"].isin(retained_track_names_s1)]
                        raw_factors_s1 = sorted([str(f) for f in meta_retained_s1["Factor"].dropna().unique() if
                                                 str(f) not in ["nan", "None", "", "NA"]])
                        factor_options_s1 = ["ALL Factors"] + raw_factors_s1
                        h3k27ac_idx_s1 = next((i for i, f in enumerate(factor_options_s1) if f.lower() == "h3k27ac"), 0)
                        selected_factor_s1 = st.selectbox(
                            "Target Epigenetic Factor:",
                            options=factor_options_s1,
                            index=h3k27ac_idx_s1,
                            key="t8_s1_factor_filter",
                            help="Restrict landscape construction to one epigenetic factor, or retain all factors."
                        )
                    else:
                        selected_factor_s1 = "ALL Factors"
                        st.info("ℹ️ Database has no 'Factor' metadata column.")

                    default_meta_idx_s1 = _default_primary_grouping_index(
                        candidate_meta_cols,
                        active_db_key,
                        prefer_organ=True,
                    )
                    chosen_meta_col_s1 = st.selectbox(
                        "Primary Grouping Annotation Field:",
                        options=candidate_meta_cols,
                        index=default_meta_idx_s1,
                        key=f"t8_s1_meta_col_v2::{active_db_key}::{selected_factor_s1}",
                        help="Annotation used to group and color reference tracks in the landscape."
                    )
            with display_panel_s1:
                with st.container(border=True):
                    (
                        heatmap_min_overlaps,
                        heatmap_max_rows,
                        heatmap_max_columns,
                        heatmap_column_strategy,
                    ) = render_heatmap_display_limits()

            if selected_factor_s1 != "ALL Factors":
                valid_tracks_s1 = meta_df[meta_df["Factor"].astype(str) == selected_factor_s1]["track_name"].dropna().unique()
                kept_cols_s1 = [c for c in mat_base.columns if c in valid_tracks_s1]
                mat_filt_s1 = mat_base[kept_cols_s1].copy()
                if drop_zeros:
                    mat_filt_s1 = mat_filt_s1[mat_filt_s1.sum(axis=1) > 0]
            else:
                mat_filt_s1 = mat_base.copy()

            st.success(
                f"🏷️ **Active Configuration:** Grouping Field: `{chosen_meta_col_s1}` | Target Factor Filter: `{selected_factor_s1}` | Active Dimensions: `{mat_filt_s1.shape[0]:,}` loci × `{mat_filt_s1.shape[1]:,}` tracks"
            )

            if mat_filt_s1.empty:
                st.warning("⚠️ No tracks or loci remained with current factor selection. Please select 'ALL Factors'.")
            else:
                n_samples_s1 = mat_filt_s1.shape[1]
                available_methods = ["K-Means (Default)", "Dynamic Tree Cut (DTC)"]

                current_method_choice = st.session_state.get("t8_clustering_method", "K-Means (Default)")
                if current_method_choice not in available_methods:
                    current_method_choice = "K-Means (Default)"
                    st.session_state["t8_clustering_method"] = current_method_choice
                default_idx = available_methods.index(current_method_choice) if current_method_choice in available_methods else 0

                if current_method_choice == "Dynamic Tree Cut (DTC)":
                    col_c1, col_c2, col_c3, col_c4 = st.columns([1.5, 1.8, 1.2, 1.0])
                    selected_method = col_c1.selectbox("Cluster Discovery Method", options=available_methods, index=default_idx,
                                                       key="t8_clustering_method", help="Algorithm used to discover locus groups from their overlap profiles.")
                    dtc_criterion = col_c2.selectbox("Cut Criterion",
                                                     options=["Tree Height (distance)", "Target Count (maxclust)",
                                                              "Local Jump (inconsistent)"], index=0, key="t8_dtc_criterion",
                                                     help="Rule used to convert the hierarchical tree into discrete clusters.")

                    if dtc_criterion == "Tree Height (distance)":
                        dtc_cut = col_c3.slider("Cut Height", 0.10, 0.90, 0.52, 0.01, key="t8_dtc_cut_slider", help="Tree height at which branches are separated into clusters.")
                        dtc_target_k = None
                    elif dtc_criterion == "Target Count (maxclust)":
                        dtc_target_k = col_c3.number_input("Target (k)", 2, 30, 6, 1, key="t8_dtc_target_k", help="Approximate maximum number of clusters requested from the tree cut.")
                        dtc_cut = None
                    else:
                        dtc_cut = col_c3.slider("Inconsistency", 0.5, 3.0, 1.5, 0.1, key="t8_dtc_incon_slider", help="Threshold for separating branches that differ from their local tree neighborhood.")
                        dtc_target_k = None

                    dtc_linkage = col_c4.selectbox("Linkage", options=["ward", "average", "complete"], index=0,
                                                   key="t8_dtc_linkage", help="Rule used to calculate distances between hierarchical clusters.")

                    col_sub1, col_sub2, col_sub3, col_sub4 = st.columns([1.5, 1.1, 1.0, 1.4])
                    deep_split = col_sub1.slider("DeepSplit Sensitivity", 0, 4, 2, 1, key="t8_dtc_deepsplit", help="Higher values favor finer subdivision of tree branches.")
                    min_cluster_size = col_sub2.number_input("Min Cluster Size", 5, 1000, 15, 5, key="t8_dtc_minsize", help="Smallest locus cluster retained as an independent group.")
                    random_seed = col_sub3.number_input("Random Seed", value=42, key="t8_seed_dtc", help="Seed used to make sampling and clustering reproducible.")
                    with col_sub4:
                        st.write("")
                        st.write("")
                        reassign_small = st.checkbox("Merge Pruned to Nearest", value=True, key="t8_dtc_reassign_small", help="Assign loci from undersized branches to the nearest retained cluster.")

                else:
                    col_c1, col_c2, col_c3 = st.columns([1.5, 1.5, 1.0])
                    selected_method = col_c1.selectbox("Cluster Discovery Method", options=available_methods, index=default_idx,
                                                       key="t8_clustering_method", help="Algorithm used to discover locus groups from their overlap profiles.")

                    if selected_method == "K-Means (Default)":
                        k_val = col_c2.number_input("Number of Clusters (k)", min_value=2, max_value=30,
                                                    value=min(6, max(2, len(mat_filt_s1))), step=1, key="t8_kmeans_k", help="Number of locus clusters produced by K-means.")
                        min_cluster_size = 1
                    elif selected_method == "HDBSCAN":
                        if not HAS_HDBSCAN:
                            col_c2.error("❌ 'hdbscan' is not installed (`pip install hdbscan`).")
                        col_h1, col_h2 = col_c2.columns(2)
                        min_pts = col_h1.number_input("HDBSCAN minPts", 5, 200, 15, step=5, key="t8_hdb_pts", help="Minimum cluster size used by HDBSCAN.")
                        min_samples = col_h2.number_input("min_samples", 2, 50, 5, step=1, key="t8_hdb_minsamp", help="Controls how conservatively HDBSCAN labels loci as dense clusters rather than noise.")
                        min_cluster_size = 1
                    else:
                        pc_choice = col_c2.selectbox("Assign Clusters Along", ["PC1 Quartiles", "PC2 Quartiles"],
                                                     key="t8_pca_split", help="Principal component whose quartiles define locus groups.")
                        min_cluster_size = 1

                    random_seed = col_c3.number_input("Random Seed", value=42, key="t8_seed_main", help="Seed used to make clustering reproducible.")

                col_k1, col_k2, col_k3 = st.columns(3)
                min_over_k = col_k1.number_input("Min Active Samples per Locus", 1, n_samples_s1, 1, step=1, key="t8_min_k", help="Remove loci overlapping fewer than this number of reference tracks.")
                max_over_k = col_k2.number_input("Max Active Samples per Locus", 1, n_samples_s1, n_samples_s1, step=1,
                                                 key="t8_max_k", help="Remove loci overlapping more than this number of reference tracks.")
                min_loci_display = min(100, max(1, len(mat_filt_s1)))
                max_peaks_sample = col_k3.number_input(
                    "Maximum loci used to fit clusters",
                    min_loci_display,
                    50000,
                    max(min_loci_display, min(10000, len(mat_filt_s1))),
                    step=500,
                    key="t8_max_peaks",
                    help="Controls the number of loci used to fit clusters. The separate display limit does not refit clusters.",
                )

                if st.button("🚀 Run Clustering & Landscape", type="primary", key="t8_run_cluster_btn"):
                    with st.spinner("Clustering loci and grouping columns by annotation..."), UsageRun("gwas"):
                        if min_over_k > max_over_k:
                            st.error("🚨 'Min Active Samples per Locus' cannot be greater than 'Max Active Samples per Locus'.")
                            st.stop()

                        row_sums = mat_filt_s1.sum(axis=1)
                        eligible_counts = row_sums[(row_sums >= min_over_k) & (row_sums <= max_over_k)].astype(np.int64)

                        if eligible_counts.empty:
                            st.warning("⚠️ No loci matched the specified criteria.")
                            st.stop()

                        if len(eligible_counts) > max_peaks_sample:
                            # For binary data variance is proportional to k*(n-k).
                            variance_rank = eligible_counts * (n_samples_s1 - eligible_counts)
                            fitted_loci = variance_rank.nlargest(int(max_peaks_sample)).index
                        else:
                            fitted_loci = eligible_counts.index
                        mat_active = mat_filt_s1.loc[fitted_loci]

                        active_cols = list(mat_active.columns)

                        n_pcs_dim = min(20, mat_active.shape[1] - 1, mat_active.shape[0] - 1)
                        pca_latent = PCA(n_components=n_pcs_dim, random_state=int(random_seed))
                        latent_space = pca_latent.fit_transform(mat_active.values.astype(float))

                        if selected_method == "K-Means (Default)":
                            km = KMeans(n_clusters=int(k_val), random_state=int(random_seed), n_init=25)
                            raw_labels = km.fit_predict(latent_space) + 1

                        elif selected_method == "Dynamic Tree Cut (DTC)":
                            hc = linkage(latent_space, method=dtc_linkage)
                            max_d = hc[:, 2].max()

                            if dtc_criterion == "Tree Height (distance)":
                                raw_labels = fcluster(hc, t=dtc_cut * max_d, criterion='distance')
                            elif dtc_criterion == "Target Count (maxclust)":
                                raw_labels = fcluster(hc, t=int(dtc_target_k), criterion='maxclust')
                            else:
                                raw_labels = fcluster(hc, t=float(dtc_cut), criterion='inconsistent')

                            if deep_split > 0:
                                current_clusters = pd.Series(raw_labels).value_counts()
                                threshold_size = len(latent_space) * max(0.12, (0.35 - (deep_split * 0.05)))
                                candidates = current_clusters[current_clusters > threshold_size].index.tolist()

                                next_new_lbl = raw_labels.max() + 1
                                refined_labels = raw_labels.copy()

                                for c_cand in candidates:
                                    sub_idx = np.where(raw_labels == c_cand)[0]
                                    if len(sub_idx) >= (min_cluster_size * 2):
                                        sub_scores = latent_space[sub_idx]
                                        k_sub = min(4, max(2, int(deep_split)))
                                        km_sub = KMeans(n_clusters=k_sub, random_state=int(random_seed), n_init=10)
                                        sub_preds = km_sub.fit_predict(sub_scores)

                                        counts_sub = pd.Series(sub_preds).value_counts()
                                        valid_subs = counts_sub[counts_sub >= min_cluster_size].index.tolist()
                                        if len(valid_subs) >= 2:
                                            for s_i, valid_s in enumerate(valid_subs):
                                                mask = sub_idx[sub_preds == valid_s]
                                                if s_i == 0:
                                                    refined_labels[mask] = c_cand
                                                else:
                                                    refined_labels[mask] = next_new_lbl
                                                    next_new_lbl += 1

                                raw_labels = refined_labels

                        elif selected_method == "HDBSCAN":
                            if not HAS_HDBSCAN:
                                st.error("Please install hdbscan (`pip install hdbscan`).")
                                st.stop()
                            import umap
                            n_neighbors = min(30, len(mat_active) - 1)
                            reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.05, n_components=2, metric='cosine',
                                                random_state=int(random_seed))
                            umap_space = reducer.fit_transform(latent_space)
                            hdb_model = hdbscan.HDBSCAN(min_cluster_size=int(min_pts), min_samples=int(min_samples),
                                                        cluster_selection_method='leaf', cluster_selection_epsilon=0.15)
                            hdb_res = hdb_model.fit_predict(umap_space)
                            raw_labels = np.array([lbl + 1 if lbl >= 0 else 0 for lbl in hdb_res])

                        else:
                            comp_vals = latent_space[:, 0 if pc_choice == "PC1 Quartiles" else 1]
                            q1, q2, q3 = np.quantile(comp_vals, [0.25, 0.50, 0.75])
                            raw_labels = np.digitize(comp_vals, bins=[q1, q2, q3]) + 1

                        label_counts = pd.Series(raw_labels).value_counts()
                        valid_clusters = [c for c in label_counts[label_counts >= min_cluster_size].index if c != 0]

                        if len(valid_clusters) < 2 and len(label_counts) >= 2:
                            valid_clusters = [c for c in label_counts.head(2).index if c != 0]

                        valid_clusters.sort(key=lambda x: label_counts[x], reverse=True)

                        if selected_method == "Dynamic Tree Cut (DTC)" and reassign_small and len(valid_clusters) > 1:
                            centroids = {c: latent_space[raw_labels == c].mean(axis=0) for c in valid_clusters}
                            centroid_matrix = np.array([centroids[c] for c in valid_clusters])
                            cluster_remap = {orig: new_id + 1 for new_id, orig in enumerate(valid_clusters)}

                            final_labels = []
                            for idx, lbl in enumerate(raw_labels):
                                if lbl in cluster_remap:
                                    final_labels.append(cluster_remap[lbl])
                                else:
                                    dists = np.linalg.norm(centroid_matrix - latent_space[idx], axis=1)
                                    final_labels.append(int(np.argmin(dists)) + 1)
                            cluster_labels = np.array(final_labels)
                        else:
                            cluster_remap = {orig: new_id + 1 for new_id, orig in enumerate(valid_clusters)}
                            cluster_labels = np.array([cluster_remap.get(lbl, 0) for lbl in raw_labels])

                        sort_order = np.argsort(np.where(cluster_labels == 0, 999999, cluster_labels))
                        ordered_clusters = cluster_labels[sort_order]
                        ordered_peaks = mat_active.index[sort_order]
                        unique_clusters = np.unique(ordered_clusters)

                        # Extension-agnostic track metadata matching
                        meta_clean_s1 = meta_df.drop_duplicates(subset=["track_name"]).copy()
                        meta_clean_s1["clean_track"] = meta_clean_s1["track_name"].astype(str).str.strip().str.replace(clean_pat, "", regex=True)
                        clean_lookup_s1 = meta_clean_s1.set_index("clean_track")[chosen_meta_col_s1].to_dict()
                        exact_lookup_s1 = meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[chosen_meta_col_s1].to_dict()

                        col_meta_series_s1 = []
                        for c in active_cols:
                            c_clean = pd.Series([c]).astype(str).str.strip().str.replace(clean_pat, "", regex=True).iloc[0]
                            col_meta_series_s1.append(clean_lookup_s1.get(c_clean, exact_lookup_s1.get(c, "Unannotated")))
                        col_meta_series = _normalize_grouping_annotations(
                            col_meta_series_s1,
                            active_cols,
                        )

                        unique_groups = sorted(
                            col_meta_series.unique().tolist(),
                            key=str.casefold,
                        )
                        if not unique_groups:
                            unique_groups = ["Unannotated"]

                        ordered_samples = []
                        for grp in unique_groups:
                            grp_tracks = col_meta_series[col_meta_series == grp].index.tolist()
                            if len(grp_tracks) > 2:
                                sub_mat = mat_active.loc[ordered_peaks, grp_tracks].values.T
                                if np.any(sub_mat.std(axis=0) > 0):
                                    dists = pdist(sub_mat, metric='jaccard')
                                    links = linkage(np.nan_to_num(dists), method='average')
                                    dend_order = dendrogram(links, no_plot=True)['leaves']
                                    ordered_samples.extend([grp_tracks[i] for i in dend_order])
                                else:
                                    ordered_samples.extend(grp_tracks)
                            else:
                                ordered_samples.extend(grp_tracks)

                        if not ordered_samples:
                            ordered_samples = list(active_cols)

                        predict_display_groups = None
                        if selected_method == "K-Means (Default)":
                            label_codes = np.array([cluster_remap.get(label, 0) for label in range(1, int(k_val) + 1)])

                            def predict_display_groups(batch):
                                return label_codes[km.predict(pca_latent.transform(batch))]

                        ordered_peaks_plot, ordered_clusters_plot, extra_display_loci = select_cluster_display_loci(
                            mat_filt_s1,
                            ordered_peaks,
                            ordered_clusters,
                            eligible_counts,
                            min_overlaps=int(heatmap_min_overlaps),
                            limit=int(heatmap_max_rows),
                            predict_groups=predict_display_groups,
                        )
                        plot_columns = sample_heatmap_columns(
                            ordered_samples,
                            col_meta_series,
                            int(heatmap_max_columns),
                            heatmap_column_strategy,
                            row_count=len(ordered_peaks_plot),
                            max_cells=CONTEXT_HEATMAP_MAX_CELLS,
                        )
                        ordered_bin_plot = mat_filt_s1.loc[ordered_peaks_plot, plot_columns]
                        requested_plot_columns = min(len(ordered_samples), int(heatmap_max_columns))
                        if len(plot_columns) < requested_plot_columns:
                            st.info(
                                f"The heatmap shows {len(plot_columns):,} of {requested_plot_columns:,} requested tracks "
                                "to keep the display within its memory limit. Analysis results are unchanged."
                            )
                        if ordered_bin_plot.empty:
                            st.warning("No loci meet the heatmap minimum-overlap threshold. The full analysis results are still available.")

                        unique_plot_clusters = np.union1d(unique_clusters, ordered_clusters_plot)
                        n_plot_clusters = len(unique_plot_clusters)

                        set1_cmap = plt.get_cmap('Set1')
                        set1_colors = [matplotlib.colors.to_hex(set1_cmap(i)) for i in range(9)]
                        if n_plot_clusters > 9:
                            set2_cmap = plt.get_cmap('Dark2')
                            set1_colors += [matplotlib.colors.to_hex(set2_cmap(i)) for i in range(8)]

                        cluster_hex_map = {}
                        for c_val in unique_plot_clusters:
                            cluster_hex_map[c_val] = "#CBD5E1" if c_val == 0 else set1_colors[
                                (int(c_val) - 1) % len(set1_colors)]

                        cluster_color_map = []
                        for i, c_val in enumerate(unique_plot_clusters):
                            color = cluster_hex_map[c_val]
                            cluster_color_map.extend([[i / n_plot_clusters, color], [(i + 1) / n_plot_clusters, color]])

                        cluster_to_idx = {c: i for i, c in enumerate(unique_plot_clusters)}
                        row_cluster_indices = np.array([cluster_to_idx[c] for c in ordered_clusters_plot])

                        raw_col_names = list(plot_columns)
                        n_cols = len(raw_col_names)
                        x_coords = display_col_names = [str(c) for c in raw_col_names]

                        sample_groups = [col_meta_series.get(c, "Unannotated") for c in raw_col_names]
                        truncated_x_ticks = [f"{name[:10]}...{name[-7:]}" if len(name) > 20 else name for name in
                                             display_col_names]

                        n_groups = len(unique_groups)
                        group_hex = top_annotation_colors(n_groups)
                        group_to_idx = {g: i for i, g in enumerate(unique_groups)}
                        col_group_indices = np.array([[group_to_idx[g] for g in sample_groups]])

                        group_color_map = []
                        for i, g_val in enumerate(unique_groups):
                            group_color_map.extend([[i / n_groups, group_hex[i]], [(i + 1) / n_groups, group_hex[i]]])

                        y_coords = [str(locus) for locus in ordered_peaks_plot]

                        fig_bin = make_subplots(
                            rows=2, cols=2,
                            row_heights=[0.035, 0.965],
                            column_widths=[0.04, 0.96],
                            shared_xaxes=True,
                            # Synchronize the left cluster annotation with the
                            # landscape when users zoom to a subset of loci.
                            shared_yaxes="rows",
                            horizontal_spacing=0.015,
                            vertical_spacing=0.012
                        )

                        fig_bin.add_trace(go.Heatmap(
                            z=col_group_indices,
                            x=x_coords,
                            y=[chosen_meta_col_s1],
                            colorscale=group_color_map,
                            zmin=-0.5,
                            zmax=n_groups - 0.5,
                            showscale=False,
                            customdata=np.array([[display_col_names[j], sample_groups[j]] for j in range(n_cols)]).reshape(1,
                                                                                                                           n_cols,
                                                                                                                           2),
                            hovertemplate=f"<b>Track:</b> %{{customdata[0]}}<br><b>{chosen_meta_col_s1}:</b> %{{customdata[1]}}<extra></extra>"
                        ), row=1, col=2)

                        fig_bin.add_trace(go.Heatmap(
                            z=row_cluster_indices.reshape(-1, 1),
                            x=["Cluster"],
                            y=y_coords,
                            colorscale=cluster_color_map,
                            zmin=-0.5,
                            zmax=n_plot_clusters - 0.5,
                            showscale=False,
                            hoverinfo="text",
                            text=[f"Cluster {c}" if c != 0 else "Unassigned (0)" for c in ordered_clusters_plot],
                            hovertemplate="<b>%{text}</b><extra></extra>"
                        ), row=2, col=1)

                        fig_bin.add_trace(go.Heatmap(
                            z=ordered_bin_plot.values,
                            x=x_coords,
                            y=y_coords,
                            colorscale=[[0.0, '#EAECEF'], [0.5, '#EAECEF'], [0.5, '#1B365D'], [1.0, '#1B365D']],
                            zmin=0,
                            zmax=1,
                            showscale=False,
                            hovertemplate=(
                                "<b>Track:</b> %{x}<br>"
                                "<b>Locus:</b> %{y}<br>"
                                "<b>Overlap state:</b> %{z}<extra></extra>"
                            )
                        ), row=2, col=2)

                        add_row_group_gaps(
                            fig_bin,
                            ordered_clusters_plot,
                            axis_pairs=((3, 3), (4, 4)),
                        )

                        cluster_centers = []
                        for c_val in unique_plot_clusters:
                            c_indices = np.where(ordered_clusters_plot == c_val)[0]
                            if len(c_indices) > 0:
                                center_idx = int(round(float(np.mean(c_indices))))
                                cluster_centers.append({
                                    'cluster': c_val,
                                    'center': y_coords[center_idx],
                                    'text': f"C{c_val}" if c_val != 0 else "0"
                                })

                        for item in cluster_centers:
                            fig_bin.add_annotation(
                                xref="x3", yref="y3",
                                x="Cluster", y=item['center'],
                                text=f"<b>{item['text']}</b>",
                                showarrow=False,
                                font=dict(size=10, color="#FFFFFF" if item['cluster'] != 0 else "#333333"),
                                xanchor="center", yanchor="middle"
                            )

                        for i, g_val in enumerate(unique_groups):
                            fig_bin.add_trace(go.Scatter(
                                x=[None], y=[None], mode='markers',
                                marker=dict(
                                    size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                    symbol='square',
                                    color=group_hex[i],
                                ),
                                name=g_val, legendgroup="Group",
                                legendgrouptitle_text=chosen_meta_col_s1,
                                legendgrouptitle_font=dict(
                                    color="#111111",
                                    size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                                ),
                                showlegend=True
                            ))

                        fig_bin.add_trace(go.Scatter(
                            x=[None], y=[None], mode='markers',
                            marker=dict(
                                size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                symbol='square',
                                color='#1B365D',
                            ),
                            name="1 (yes)", legendgroup="Overlap state",
                            legendgrouptitle_text="Overlap state",
                            legendgrouptitle_font=dict(
                                color="#111111",
                                size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                            ),
                            showlegend=True
                        ))
                        fig_bin.add_trace(go.Scatter(
                            x=[None], y=[None], mode='markers',
                            marker=dict(
                                size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                symbol='square',
                                color='#EAECEF',
                                line=dict(color='#CBD5E1', width=1),
                            ),
                            name="0 (no)", legendgroup="Overlap state",
                            showlegend=True
                        ))

                        visible_clusters = np.unique(ordered_clusters_plot)
                        for c_val in visible_clusters:
                            label_name = f"Cluster {c_val}" if c_val != 0 else "Unassigned (0)"
                            fig_bin.add_trace(go.Scatter(
                                x=[None], y=[None], mode='markers',
                                marker=dict(
                                    size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                    symbol='square',
                                    color=cluster_hex_map[c_val],
                                ),
                                name=label_name, legendgroup="Clusters",
                                legendgrouptitle_text="Locus Clusters" if c_val == visible_clusters[0] else None,
                                legendgrouptitle_font=dict(
                                    color="#111111",
                                    size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                                ) if c_val == visible_clusters[0] else None,
                                showlegend=True
                            ))

                        if selected_method == "K-Means (Default)":
                            method_info = f"K-Means (k={k_val})"
                        elif selected_method == "Dynamic Tree Cut (DTC)":
                            cut_str = f"Cut={dtc_cut:.2f}" if dtc_cut is not None else f"TargetK={dtc_target_k}"
                            method_info = f"DTC ({cut_str}, DeepSplit={deep_split})"
                        elif selected_method == "HDBSCAN":
                            method_info = f"HDBSCAN (minPts={min_pts})"
                        else:
                            method_info = f"PCA ({pc_choice})"

                        display_detail = (
                            f"{len(ordered_peaks_plot):,} shown; {extra_display_loci:,} assigned for display only"
                            if extra_display_loci else f"{len(ordered_peaks_plot):,} of {len(ordered_peaks):,} loci"
                        )
                        fig_bin.update_layout(
                            title=dict(
                                text=(
                                    f"<b>Discrete Binary Presence</b> — {method_info} ({display_detail})<br>"
                                    f"<sup><b>Grouping Field:</b> {chosen_meta_col_s1} | <b>Target Factor:</b> {selected_factor_s1}</sup>"
                                ),
                                font=dict(
                                    color="#111111",
                                    size=CONTEXT_HEATMAP_TITLE_FONT_SIZE,
                                )
                            ),
                            xaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
                            xaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
                            xaxis3=dict(showticklabels=False, fixedrange=True),
                            xaxis4=dict(side='bottom', tickangle=-45, tickmode='array', tickvals=x_coords,
                                        ticktext=truncated_x_ticks, showticklabels=n_cols <= 25,
                                        tickfont=dict(color="#222222", size=10)),
                            yaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
                            yaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
                            yaxis3=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed'),
                            yaxis4=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed',
                                        title=None),
                            height=640,
                            margin=dict(l=40, t=70, b=120, r=300),
                            template="plotly_white",
                            paper_bgcolor='white',
                            plot_bgcolor='white',
                            legend=dict(y=1.0, x=1.02, yanchor="top", xanchor="left", font=dict(size=CONTEXT_HEATMAP_LEGEND_FONT_SIZE, color="#222222"),
                                        bgcolor="rgba(255, 255, 255, 0.95)", bordercolor="#E0E0E0", borderwidth=1)
                        )

                        st.session_state['t8_cluster_df'] = pd.DataFrame(
                            {'locus_id': ordered_peaks, 'cluster': ordered_clusters})
                        st.session_state['t8_heatmap_fig'] = fig_bin
                        st.session_state['t8_cluster_method_info'] = method_info
                        st.session_state['t8_mat_active'] = mat_active
                        st.session_state['t8_ordered_samples'] = ordered_samples

                if st.session_state.get('t8_heatmap_fig') is not None and st.session_state.get('t8_cluster_df') is not None:
                    proto_df = st.session_state['t8_cluster_df']
                    render_adaptive_heatmap(
                        st.session_state['t8_heatmap_fig'],
                        key="t8_primary_heatmap",
                        prefer_tilesig=True,
                    )

                    figure_col_s1, col_dl2, col_dl3 = st.columns(3)
                    render_plotly_figure_downloads(
                        st.session_state['t8_heatmap_fig'],
                        file_stem="PeakSig_Epigenetic_Context_Landscape",
                        key_prefix="t8_context_landscape",
                        width=1400,
                        height=750,
                        container=figure_col_s1,
                    )
                    col_dl2.download_button("📋 Download Assignments (.CSV)", proto_df.to_csv(index=False).encode('utf-8'),
                                            "PeakSig_Epigenetic_Context_Assignments.csv", "text/csv", key="t8_dl_assign_csv")

                    zip_buffer = io.BytesIO()
                    with zipfile.ZipFile(zip_buffer, "w") as zf:
                        for p_id in sorted(proto_df['cluster'].unique()):
                            p_loci = proto_df[proto_df['cluster'] == p_id]['locus_id']
                            coords = p_loci.str.extract(r'([^:]+):(\d+)-(\d+)')
                            coords.columns = ['chrom', 'start', 'end']
                            coords['chrom'] = coords['chrom'].apply(lambda x: x if str(x).startswith('chr') else f"chr{x}")
                            zf.writestr(f"cluster_{p_id}_loci.bed", coords.to_csv(sep="\t", header=False, index=False))

                    col_dl3.download_button("📥 Download Cluster BEDs (.ZIP)", zip_buffer.getvalue(), "gwas_clusters.zip",
                                            "application/zip", key="t8_dl_proto_zip")

                    # 📊 SECTION I SUMMARY DISTRIBUTIONS: BOXPLOT
                    st.markdown("---")
                    st.markdown("### 📊 Binary Landscape Signal Distribution")
                    st.caption(
                        f"Profiles chromatin accessibility distribution across **{chosen_meta_col_s1}** annotations stratified by cluster."
                    )

                    mat_active = st.session_state.get('t8_mat_active')
                    if mat_active is None:
                        mat_active = mat_filt_s1.loc[mat_filt_s1.index.intersection(proto_df['locus_id'])]

                    valid_c_ids = sorted([c for c in proto_df['cluster'].unique() if c != 0])
                    cluster_picker_opts = ["All Clusters (Global)"] + [f"Cluster {c}" for c in valid_c_ids]

                    col_sb1, col_sb2 = st.columns([1.5, 1.5])
                    with col_sb1:
                        selected_cluster_target = col_sb1.selectbox(
                            "Evaluate Loci Across:",
                            options=cluster_picker_opts,
                            index=0,
                            key="t8_dist_target_cluster",
                            help="Choose whether to summarize all discovered loci or one selected cluster."
                        )
                    with col_sb2:
                        show_outliers_box = col_sb2.checkbox(
                            "Show Individual Loci / Outliers",
                            value=True,
                            key="t8_dist_show_pts",
                            help="Overlay individual locus values on the distribution boxplots."
                        )

                    if selected_cluster_target == "All Clusters (Global)":
                        active_loci_sub = proto_df['locus_id']
                        cluster_label_hdr = "All Clusters"
                    else:
                        c_num = int(selected_cluster_target.replace("Cluster ", ""))
                        active_loci_sub = proto_df[proto_df['cluster'] == c_num]['locus_id']
                        cluster_label_hdr = f"Cluster {c_num}"

                    sub_mat_eval = mat_active.loc[mat_active.index.intersection(active_loci_sub)]

                    meta_clean_eval = meta_df.drop_duplicates(subset=["track_name"]).copy()
                    meta_clean_eval["clean_track"] = meta_clean_eval["track_name"].astype(str).str.strip().str.replace(clean_pat, "", regex=True)
                    clean_lookup_eval = meta_clean_eval.set_index("clean_track")[chosen_meta_col_s1].to_dict()
                    exact_lookup_eval = meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[chosen_meta_col_s1].to_dict()

                    col_annotations_list = []
                    for c in sub_mat_eval.columns:
                        c_clean = pd.Series([c]).astype(str).str.strip().str.replace(clean_pat, "", regex=True).iloc[0]
                        col_annotations_list.append(clean_lookup_eval.get(c_clean, exact_lookup_eval.get(c, "Unannotated")))
                    col_annotations = _normalize_grouping_annotations(
                        col_annotations_list,
                        sub_mat_eval.columns,
                    )

                    unique_annots = sorted(
                        [a for a in col_annotations.unique().tolist() if a != "Unannotated"],
                        key=str.casefold,
                    )

                    dist_records = []
                    for ann in unique_annots:
                        ann_tracks = col_annotations[col_annotations == ann].index
                        if len(ann_tracks) > 0:
                            pct_vals = (sub_mat_eval[ann_tracks].mean(axis=1) * 100.0).values
                            for val in pct_vals:
                                dist_records.append({
                                    "Annotation": ann,
                                    "pct_open": val
                                })

                    df_dist_plot = pd.DataFrame(dist_records)

                    if df_dist_plot.empty:
                        st.info("No active signals found for this cluster under the selected metadata.")
                    else:
                        annot_order = (
                            df_dist_plot.groupby("Annotation")["pct_open"]
                            .median()
                            .sort_values(ascending=False)
                            .index.tolist()
                        )
                        df_dist_plot["Annotation"] = pd.Categorical(df_dist_plot["Annotation"], categories=annot_order,
                                                                    ordered=True)
                        df_dist_plot = df_dist_plot.sort_values("Annotation")

                        box_chart_height = categorical_plot_height(len(annot_order), minimum=320)
                        pts_style = 'all' if show_outliers_box and len(df_dist_plot) <= 3500 else (
                            'outliers' if show_outliers_box else False)

                        qual_palette = px.colors.qualitative.Plotly + px.colors.qualitative.Dark24
                        annot_colors = {
                            a: qual_palette[idx % len(qual_palette)]
                            for idx, a in enumerate(annot_order)
                        }

                        fig_dist_box = px.box(
                            df_dist_plot,
                            x="pct_open",
                            y="Annotation",
                            color="Annotation",
                            color_discrete_map=annot_colors,
                            category_orders={"Annotation": annot_order},
                            points=pts_style,
                            orientation="h",
                            template="plotly_white",
                            height=box_chart_height,
                            labels={
                                "pct_open": "Track overlaps (%)",
                                "Annotation": chosen_meta_col_s1
                            }
                        )
                        fig_dist_box.update_traces(
                            jitter=0.25,
                            pointpos=0,
                            marker=dict(size=4.5, opacity=0.75, line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                        )
                        fig_dist_box.update_layout(
                            title=dict(
                                text=(
                                    f"<b>{chosen_meta_col_s1} Overlap Distribution ({cluster_label_hdr})</b><br>"
                                    f"<sup><b>Target Factor:</b> {selected_factor_s1} | Evaluated across {len(sub_mat_eval):,} Loci</sup>"
                                ),
                                font=dict(size=14, color="#111111")
                            ),
                            showlegend=False,
                            boxgap=0.35,
                            xaxis=dict(
                                side='top',
                                showgrid=True,
                                gridcolor="rgba(200, 200, 200, 0.4)",
                                range=[0, 100],
                                title="Track overlaps (%)"
                            ),
                            yaxis=dict(
                                categoryorder='array',
                                categoryarray=list(reversed(annot_order)),
                                showgrid=False,
                                title=chosen_meta_col_s1,
                                tickfont=dict(size=11)
                            ),
                            margin=dict(l=220, t=90, b=30, r=40)
                        )
                        fig_dist_box = _style_context_distribution_figure(fig_dist_box)

                        render_responsive_plotly_chart(
                            fig_dist_box, key="t8_summary_dist_boxplot", viewport_fraction=0.5
                        )

                        distribution_stem = (
                            f"PeakSig_{cluster_label_hdr.replace(' ', '_')}_{chosen_meta_col_s1}_Dist"
                        )
                        distribution_figure_col_s1, distribution_csv_col_s1 = st.columns(2)
                        render_plotly_figure_downloads(
                            fig_dist_box,
                            file_stem=distribution_stem,
                            key_prefix="t8_cluster_distribution",
                            width=1200,
                            height=box_chart_height + 60,
                            container=distribution_figure_col_s1,
                        )
                        distribution_csv_col_s1.download_button(
                            "📋 Download Distribution Data (.CSV)",
                            df_dist_plot.to_csv(index=False).encode('utf-8'),
                            f"PeakSig_{cluster_label_hdr.replace(' ', '_')}_{chosen_meta_col_s1}_Dist.csv",
                            "text/csv",
                            key="t8_dl_dist_csv"
                        )

                    # SECTION I-B: CLUSTER-BASED DRIVER DISCOVERY
                    st.divider()
                    st.subheader("🎯 Epigenetic Driver Discovery (Cluster-based PeakSig Enrichment)")
                    st.caption(
                        "Profiles differential transcription factor and chromatin mark enrichment per cluster using Tab 1's multi-level visualization architecture."
                    )

                    valid_clusters = sorted([c for c in proto_df['cluster'].unique() if c != 0])

                    st.markdown("#### Database & Statistical Parameters")
                    sel_db_cluster = render_database_selector(
                        "Enrichment reference database",
                        key="t8_enrich_db_choice",
                        database_config=db_config,
                        default_database="Cistrome Tranfac",
                    )
                    col_ef2, col_ef3 = st.columns(2)
                    min_overlap = col_ef2.number_input(
                        "Filter: Min Overlap Loci:",
                        value=1,
                        min_value=1,
                        key="t8_min_overlap",
                        help="Require at least this many query loci to overlap a reference track."
                    )

                    is_single_track_c = is_single_observation_reference(sel_db_cluster)
                    default_min_tracks_c = 1 if is_single_track_c else 3
                    min_samp_c = col_ef3.number_input(
                        "Min Samples per Factor/Label:",
                        value=default_min_tracks_c,
                        min_value=1,
                        key="t8_min_samp_cluster",
                        help="Hide factors or labels represented by fewer reference tracks than this threshold."
                    )

                    enrich_scope = st.radio(
                        "Cluster Execution Scope:",
                        options=["All Discovered Clusters", "Select Specific Clusters"],
                        horizontal=True,
                        key="t8_enrich_scope_radio",
                        help="Run marker enrichment for every discovered cluster or only selected clusters."
                    )

                    if enrich_scope == "Select Specific Clusters":
                        target_clusters = st.multiselect(
                            "Target Clusters to Process:",
                            options=valid_clusters,
                            default=valid_clusters[:2] if len(valid_clusters) > 1 else valid_clusters,
                            key="t8_selected_clusters_tab1",
                            help="Clusters for which independent PeakSig enrichment analyses will be run."
                        )
                    else:
                        target_clusters = valid_clusters

                    if st.button("🚀 Run Cluster Marker Discovery", type="primary", key="t8_btn_run_cluster_enrich"):
                        if not target_clusters:
                            st.error("🚨 Please select at least one cluster to analyze.")
                        elif not sel_db_cluster or sel_db_cluster not in db_config:
                            st.error("🚨 Please select a valid reference database.")
                        else:
                            t0 = time.time()
                            try:
                                pbar_c = st.progress(0, text="Initializing PeakSig Engine & Global Query...")
                                db_p = db_config[sel_db_cluster]["path"]
                                m_df = get_cached_metadata_for_db(sel_db_cluster, db_config[sel_db_cluster]["map"])

                                q_total_global = len(proto_df)
                                bed_strings_global = proto_df['locus_id'].str.replace(':', '\t', regex=False).str.replace('-',
                                                                                                                          '\t',
                                                                                                                          regex=False) + '\n'
                                bed_bytes_global = ''.join(bed_strings_global).encode('utf-8')

                                res_global = run_peaksig(db_p, bed_bytes_global, pbar=None)
                                res_global.set_index('track_id', inplace=True)
                                global_overlaps = res_global['exact_overlap_query_peaks'].rename('global_overlap')

                                all_results = []
                                for i, cid in enumerate(target_clusters):
                                    pbar_c.progress(
                                        int(((i + 0.5) / len(target_clusters)) * 100),
                                        text=f"Scoring Cluster {cid} ({i + 1}/{len(target_clusters)})..."
                                    )

                                    sub_df = proto_df[proto_df['cluster'] == cid]
                                    q_total_cluster = len(sub_df)

                                    bed_strings = sub_df['locus_id'].str.replace(':', '\t', regex=False).str.replace('-', '\t',
                                                                                                                     regex=False) + '\n'
                                    bed_bytes = ''.join(bed_strings).encode('utf-8')

                                    res_cluster = run_peaksig(db_p, bed_bytes, pbar=None)
                                    res_cluster.set_index('track_id', inplace=True)

                                    df_math = res_cluster[['track_name', 'exact_overlap_query_peaks', 'giggle_score']].join(
                                        global_overlaps, how='inner')
                                    df_math = df_math[df_math['exact_overlap_query_peaks'] >= min_overlap].copy()

                                    if df_math.empty:
                                        continue

                                    obs_fg = df_math['exact_overlap_query_peaks'].fillna(0).to_numpy().astype(float)
                                    unshared_fg = np.maximum(0, q_total_cluster - obs_fg)
                                    obs_bg = np.maximum(0,
                                                        df_math['global_overlap'].fillna(0).to_numpy().astype(float) - obs_fg)
                                    unshared_bg = np.maximum(0, (q_total_global - q_total_cluster) - obs_bg)

                                    OR = (obs_fg * unshared_bg) / ((unshared_fg * obs_bg) + 1e-5)
                                    df_math['OR'] = OR
                                    df_math['Log2OR'] = np.log2(df_math['OR'].replace(0, 0.001))

                                    n_total = obs_fg + unshared_fg + obs_bg + unshared_bg
                                    exp_1 = ((obs_fg + unshared_fg) * (obs_fg + obs_bg)) / n_total
                                    exp_2 = ((obs_fg + unshared_fg) * (unshared_fg + unshared_bg)) / n_total
                                    exp_3 = ((obs_bg + unshared_bg) * (obs_fg + obs_bg)) / n_total
                                    exp_4 = ((obs_bg + unshared_bg) * (unshared_fg + unshared_bg)) / n_total

                                    chi2_stat = (
                                            (np.abs(obs_fg - exp_1) - 0.5) ** 2 / exp_1 +
                                            (np.abs(unshared_fg - exp_2) - 0.5) ** 2 / exp_2 +
                                            (np.abs(obs_bg - exp_3) - 0.5) ** 2 / exp_3 +
                                            (np.abs(unshared_bg - exp_4) - 0.5) ** 2 / exp_4
                                    )
                                    df_math['Pval'] = chi2.sf(chi2_stat, df=1)
                                    df_math = add_fdr_qvalues(df_math, pval_col='Pval')
                                    df_math['MinusLog10Pval'] = -np.log10(df_math['Pval'].replace(0, 1e-300))

                                    # The combined Cistrome mapping uses source-level numeric IDs,
                                    # whereas each BEDXP2 collection has its own local track IDs.
                                    # Join through the canonical track/GEO accession instead.
                                    df_math = merge_track_metadata(df_math.reset_index(), m_df)

                                    if 'track_name_x' in df_math.columns:
                                        df_math = df_math.rename(columns={'track_name_x': 'track_name'})
                                        df_math = df_math.drop(columns=['track_name_y'], errors='ignore')
                                    elif 'track_name' not in df_math.columns:
                                        df_math['track_name'] = df_math['track_id'].astype(str)

                                    df_math['Cluster'] = f"Cluster {cid}"
                                    df_math['Cluster_ID'] = cid
                                    df_math['Observed Hits'] = df_math['exact_overlap_query_peaks']
                                    df_math['Overlap_Ratio'] = df_math['exact_overlap_query_peaks'] / q_total_cluster

                                    all_results.append(df_math)

                                pbar_c.progress(100, text="Cluster Discovery Complete!")
                                time.sleep(0.3)
                                pbar_c.empty()

                                if all_results:
                                    final_res = pd.concat(all_results, ignore_index=True)
                                    final_res = build_enrichment_output(
                                        final_res,
                                        metadata=m_df,
                                        reference_database=sel_db_cluster,
                                    )
                                    st.session_state['t8_enrich_res'] = final_res
                                    st.session_state['t8_active_enrich_db'] = sel_db_cluster
                                    st.success(
                                        f"✅ Discovered markers across {len(target_clusters)} cluster(s) in {time.time() - t0:.2f}s!")
                                else:
                                    st.warning("⚠️ No database tracks met the minimum overlap threshold.")

                            except Exception as e:
                                st.error(f"🚨 Enrichment Error: {e}")

                    # RENDERING MULTI-LEVEL PROFILES PER CLUSTER
                    if st.session_state.get('t8_enrich_res') is not None:
                        res_df_all = st.session_state['t8_enrich_res']
                        _, all_gwas_tables_col = st.columns([3, 1])
                        combined_gwas = res_df_all.copy()
                        if 'Cluster_ID' in combined_gwas.columns:
                            combined_gwas.insert(
                                0, "Input_or_Group",
                                combined_gwas['Cluster_ID'].map(lambda value: f"Cluster {value}"),
                            )
                        combined_gwas = build_enrichment_output(
                            combined_gwas,
                            reference_database=st.session_state.get('t8_active_enrich_db'),
                        )
                        all_gwas_tables_col.download_button(
                            "📥 Download all cluster tables",
                            combined_gwas.to_csv(index=False).encode("utf-8"),
                            "PeakSig_All_Context_Cluster_Tables.csv",
                            "text/csv",
                            key="t8_download_all_cluster_tables",
                            width="stretch",
                        )
                        active_enrich_db_key = st.session_state.get('t8_active_enrich_db', '')
                        active_enrich_db = active_enrich_db_key.upper()
                        active_enrich_db_id = database_id(active_enrich_db_key) or ""
                        active_enrich_defaults = database_defaults(active_enrich_db_key)

                        is_histone_ib = active_enrich_db_id == "encode_histone"
                        is_tf_ib = active_enrich_db_id == "encode_tfs"
                        is_atac_ib = active_enrich_db_id == "encode_atac_encode_only"
                        is_encode_ib = is_histone_ib or is_tf_ib or is_atac_ib
                        is_cistrome_accessibility_ib = (
                            active_enrich_db_id == "cistrome_chromatin_accessibility"
                        )
                        is_tcga_atac_ib = active_enrich_db_id == "tcga_atac"
                        has_factor_metadata_ib = (
                            'Factor' in res_df_all.columns and res_df_all['Factor'].notna().any()
                        )

                        st.markdown("---")
                        st.subheader("Refine factor and sample annotations")

                        if has_factor_metadata_ib:
                            col_g1, col_g2, col_g3, col_g4 = st.columns([1.5, 1.5, 1.2, 1.1], gap="small")
                        else:
                            col_g1, col_g4 = st.columns(2, gap="small")

                        if has_factor_metadata_ib:
                            grouping_candidates_ib = [c for c in candidate_meta_cols if c in res_df_all.columns]
                            for grouping_column in available_grouping_columns(res_df_all):
                                if grouping_column not in grouping_candidates_ib:
                                    grouping_candidates_ib.append(grouping_column)
                            grouping_options_ib = ["None (General Enrichment)"] + (
                                grouping_candidates_ib if grouping_candidates_ib else ["track_name"])

                            all_factors_ib = set()
                            if 'Factor' in res_df_all.columns:
                                all_factors_ib = set(res_df_all['Factor'].dropna().astype(str).unique())
                                all_factors_ib.discard("Unannotated")
                                all_factors_ib.discard("nan")

                            factor_options_ib = ["ALL Factors"] + sorted(list(all_factors_ib))
                            total_f_count_ib = len(all_factors_ib) if all_factors_ib else 1
                            default_top_ib = total_f_count_ib if total_f_count_ib <= 40 or is_histone_ib else min(25,
                                                                                                                  total_f_count_ib)

                            if not is_atac_ib:
                                global_factor_ib = col_g1.selectbox(
                                    "Target Factor",
                                    options=factor_options_ib,
                                    index=(
                                        factor_options_ib.index(active_enrich_defaults.get("target_factor"))
                                        if active_enrich_defaults.get("target_factor") in factor_options_ib
                                        else 0
                                    ),
                                    key=f"t8_ib_factor_ctrl::{active_enrich_db}::cistrome_defaults_v1",
                                    help="Restrict the enrichment plot to one factor, or retain all factors."
                                )
                            elif is_atac_ib:
                                col_g1.text_input("Active Modality", value="ATAC (All Tracks)", disabled=True,
                                                  key="t8_ib_atac_ctrl",
                                                  help="ATAC collections contain one active accessibility modality across all tracks.")
                                global_factor_ib = "ATAC"
                            else:
                                global_factor_ib = "ALL Factors"

                            broad_organ_option_ib = next(
                                (option for option in grouping_options_ib if str(option).lower() == "broad_organ"),
                                None,
                            )
                            organ_option_ib = next(
                                (option for option in grouping_options_ib if str(option).lower() == "organ"),
                                None,
                            )
                            configured_group_ib = active_enrich_defaults.get("grouping_annotation")
                            if configured_group_ib in grouping_options_ib:
                                default_group_index_ib = grouping_options_ib.index(configured_group_ib)
                            elif (
                                is_encode_ib
                                and global_factor_ib != "ALL Factors"
                                and broad_organ_option_ib is not None
                            ):
                                default_group_index_ib = grouping_options_ib.index(broad_organ_option_ib)
                            else:
                                default_group_index_ib = 0
                            global_group_ib = col_g2.selectbox(
                                "Grouping Annotation",
                                options=grouping_options_ib,
                                index=default_group_index_ib,
                                key=f"t8_ib_group_ctrl::{active_enrich_db}::{global_factor_ib}",
                                help="Annotation used to combine reference tracks into plot rows."
                            )

                            global_topn_ib = col_g3.number_input(
                                "Top Factors/Groups",
                                min_value=1,
                                max_value=max(1, total_f_count_ib),
                                value=max(1, default_top_ib),
                                step=1,
                                key="t8_ib_topn_ctrl",
                                help="Maximum number of top-ranked factors or annotation groups to display."
                            )

                        else:
                            col_map_t1 = {c.lower(): c for c in res_df_all.columns}
                            chosen_l_t1 = 'track_name'
                            for cand in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                                if cand in col_map_t1:
                                    chosen_l_t1 = col_map_t1[cand]
                                    break

                            all_cand_labels_ib = set(res_df_all[chosen_l_t1].dropna().astype(str).unique())
                            total_non_ib = max(1, len(all_cand_labels_ib))
                            default_top_ib = total_non_ib if total_non_ib <= 40 else min(25, total_non_ib)

                            global_topn_ib = col_g1.number_input(
                                "Top Factors to Display",
                                min_value=1,
                                max_value=total_non_ib,
                                value=default_top_ib,
                                step=5,
                                key="t8_ib_nonencode_topn",
                                help="Maximum number of top-ranked factors or labels to display."
                            )
                            global_factor_ib = "ALL Factors"
                            global_group_ib = "None (General Enrichment)"

                        min_box_samples_ib = render_minimum_boxplot_samples(
                            key_prefix="t8_unsup_boxplot",
                            container=col_g4,
                            database_name=active_enrich_db_key,
                        )
                        (selected_group_values_ib, primary_enrich_metric,
                         metric_column, dot_metric_ib) = _render_context_annotation_refinement(
                            res_df_all, factor=global_factor_ib, grouping=global_group_ib,
                            filter_key=f"t8_unsup_group_filter::{active_enrich_db}", boxplot_key="t8_unsup_boxplot",
                            metric_key="t8_enrich_metric_choice",
                            dot_size_key="t8_ib_dot_size_metric",
                        )
                        cluster_ids_available = sorted(res_df_all['Cluster_ID'].unique())
                        ib_cluster_tabs = st.tabs([f"🎯 Cluster {cid}" for cid in cluster_ids_available])

                        for tab_idx_c, cid in enumerate(cluster_ids_available):
                            with ib_cluster_tabs[tab_idx_c]:
                                df_c = res_df_all[res_df_all['Cluster_ID'] == cid].copy()

                                st.success(
                                    f"🏷️ **Active Configuration:** Cluster: `Cluster {cid}` | "
                                    f"Database: `{active_enrich_db}` | Metric: `{primary_enrich_metric}` | "
                                    f"Grouping Field: `{global_group_ib}` | Target Factor: `{global_factor_ib}`"
                                )

                                if has_factor_metadata_ib:
                                    has_grouping_ib = (global_group_ib != "None (General Enrichment)")
                                    sel_grp_col_ib = global_group_ib if has_grouping_ib else "Factor"

                                    if 'Factor' in df_c.columns:
                                        df_c['Factor'] = df_c['Factor'].astype(str).replace(
                                            r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna(
                                            "Unannotated")
                                    if has_grouping_ib and sel_grp_col_ib in df_c.columns:
                                        df_c[sel_grp_col_ib] = df_c[sel_grp_col_ib].astype(str).replace(
                                            r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna(
                                            "Unannotated")
                                    if (
                                        selected_group_values_ib
                                        and selected_group_values_ib["values"]
                                    ):
                                        filter_column_ib = find_column(
                                            df_c, str(selected_group_values_ib["column"])
                                        )
                                    else:
                                        filter_column_ib = None
                                    if filter_column_ib:
                                        df_c = df_c[
                                            df_c[filter_column_ib].astype("string").str.strip().isin(
                                                selected_group_values_ib["values"]
                                            )
                                        ].copy()

                                    target_eval_col_ib = sel_grp_col_ib if has_grouping_ib else (
                                        'Factor' if 'Factor' in df_c.columns else 'track_name')
                                    effective_min_ib = min_samp_c
                                    is_dot_matrix_ib = has_grouping_ib and global_factor_ib == "ALL Factors"
                                    if (
                                        not is_dot_matrix_ib
                                        and not is_single_observation_reference(active_enrich_db)
                                    ):
                                        effective_min_ib = max(effective_min_ib, min_box_samples_ib)
                                    counts_ib = df_c.groupby(target_eval_col_ib)['track_id'].transform('count')
                                    df_c = df_c[counts_ib >= effective_min_ib].copy()

                                    if df_c.empty:
                                        st.warning(f"⚠️ No tracks passed the minimum samples filter ({effective_min_ib}).")
                                    else:
                                        if not has_grouping_ib:
                                            plot_label_c = 'Factor' if 'Factor' in df_c.columns else 'track_name'
                                            all_ranked_c = (
                                                df_c.groupby(plot_label_c)[metric_column]
                                                .median()
                                                .sort_values(ascending=False)
                                                .index.tolist()
                                            )
                                            ord_display_c = all_ranked_c[:int(global_topn_ib)]
                                            df_plot_c = df_c[df_c[plot_label_c].isin(ord_display_c)].copy()

                                            df_plot_c[plot_label_c] = pd.Categorical(df_plot_c[plot_label_c],
                                                                                     categories=ord_display_c, ordered=True)
                                            df_plot_c = df_plot_c.sort_values(plot_label_c)

                                            chart_h_c = categorical_plot_height(len(ord_display_c), has_legend=True)
                                            h_data_c = [c for c in candidate_meta_cols + ['Observed Hits', 'Pval', 'FDR_qval'] if c in df_plot_c.columns]

                                            fig_c = px.box(
                                                df_plot_c,
                                                x=metric_column,
                                                y=plot_label_c,
                                                color=plot_label_c,
                                                hover_data=h_data_c,
                                                template='simple_white',
                                                height=chart_h_c,
                                                points=False,
                                                color_discrete_sequence=px.colors.qualitative.Plotly
                                            )
                                            fig_c.update_traces(
                                                boxpoints=False,
                                                pointpos=0,
                                                jitter=0.25,
                                                marker=dict(size=4.5, opacity=0.75,
                                                    line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                            )
                                            fig_c = add_bordered_boxplot_points(
                                                fig_c, df_plot_c, x=metric_column, y=plot_label_c,
                                                category_order=list(ord_display_c),
                                                force_bar=is_single_observation_reference(active_enrich_db),
                                                settings_key_prefix="t8_unsup_boxplot",
                                            )
                                            if metric_column == "Log2OR":
                                                fig_c.add_vline(x=0, line_dash="dash", line_color="red", line_width=1.5)

                                            fig_c.update_layout(
                                                title=dict(
                                                    text=f"<b>Cluster {cid}: Enrichment Profile ({plot_label_c.capitalize()})</b>",
                                                    font=dict(size=15, color="#111111")
                                                ),
                                                showlegend=True,
                                                yaxis={
                                                    'categoryorder': 'array',
                                                    'categoryarray': list(reversed(ord_display_c)),
                                                    'showgrid': False,
                                                    'showline': False
                                                },
                                                xaxis={'side': 'top', 'showgrid': True, 'gridcolor': "rgba(200, 200, 200, 0.4)",
                                                       'showline': False},
                                                margin=dict(l=150, t=80, b=20, r=20)
                                            )

                                            render_responsive_plotly_chart(
                                                fig_c, key=f"t8_box_ib_{cid}", viewport_fraction=0.5
                                            )

                                        elif has_grouping_ib and (global_factor_ib == "ALL Factors"):
                                            agg_c = (
                                                df_c.groupby(['Factor', sel_grp_col_ib])
                                                .agg(
                                                    Median_Score=(metric_column, 'median'),
                                                    Max_Score=(metric_column, 'max'),
                                                    Track_Count=('track_id', 'count')
                                                )
                                                .reset_index()
                                            )
                                            ranked_f_c = (
                                                df_c.groupby('Factor')[metric_column]
                                                .median()
                                                .sort_values(ascending=False)
                                                .index.tolist()
                                            )
                                            display_f_c = ranked_f_c[:int(global_topn_ib)]
                                            agg_plot_c = agg_c[agg_c['Factor'].isin(display_f_c)].copy()

                                            if dot_metric_ib == "Enrichment Score":
                                                agg_plot_c['Plot_Size'] = agg_plot_c['Median_Score'].clip(lower=0.0) + 1.0
                                            else:
                                                agg_plot_c['Plot_Size'] = agg_plot_c['Track_Count'].astype(float)

                                            chart_h_c = categorical_plot_height(len(display_f_c), minimum=340)

                                            fig_c = px.scatter(
                                                agg_plot_c,
                                                x=sel_grp_col_ib,
                                                y='Factor',
                                                color='Median_Score',
                                                size='Plot_Size',
                                                size_max=22,
                                                color_continuous_scale='Reds',
                                                hover_data={
                                                    'Median_Score': ':.2f',
                                                    'Track_Count': True,
                                                    'Max_Score': ':.2f',
                                                    'Plot_Size': False,
                                                    sel_grp_col_ib: True,
                                                    'Factor': True
                                                },
                                                template='simple_white',
                                                height=chart_h_c
                                            )
                                            fig_c.update_layout(
                                                title=dict(
                                                    text=f"<b>Cluster {cid}: Enrichment Matrix (Factors vs. {sel_grp_col_ib})</b>",
                                                    font=dict(size=15)),
                                                xaxis=dict(side='top', tickangle=-45, showgrid=True,
                                                           gridcolor="rgba(200, 200, 200, 0.2)",
                                                           title=dict(text=sel_grp_col_ib, font=dict(size=13))),
                                                yaxis={
                                                    'categoryorder': 'array',
                                                    'categoryarray': list(reversed(display_f_c)),
                                                    'showgrid': True,
                                                    'gridcolor': "rgba(200, 200, 200, 0.2)",
                                                    'title': dict(text="Factor", font=dict(size=13))
                                                },
                                                coloraxis_colorbar=dict(title=f"Median {primary_enrich_metric}"),
                                                margin=dict(l=150, t=110, b=30, r=30)
                                            )

                                            render_responsive_plotly_chart(fig_c, key=f"t8_matrix_ib_{cid}")

                                        else:
                                            df_sub_c = df_c[
                                                df_c['Factor'] == global_factor_ib].copy() if not is_atac_ib else df_c.copy()

                                            if df_sub_c.empty:
                                                st.warning(f"No tracks found for {global_factor_ib} in Cluster {cid}.")
                                            else:
                                                ranked_grp_c = (
                                                    df_sub_c.groupby(sel_grp_col_ib)[metric_column]
                                                    .median()
                                                    .sort_values(ascending=False)
                                                    .index.tolist()
                                                )
                                                display_grp_c = ranked_grp_c[:int(global_topn_ib)]
                                                df_sub_plot_c = df_sub_c[df_sub_c[sel_grp_col_ib].isin(display_grp_c)].copy()

                                                df_sub_plot_c[sel_grp_col_ib] = pd.Categorical(df_sub_plot_c[sel_grp_col_ib],
                                                                                               categories=display_grp_c,
                                                                                               ordered=True)
                                                df_sub_plot_c = df_sub_plot_c.sort_values(sel_grp_col_ib)

                                                chart_h_c = categorical_plot_height(len(display_grp_c), has_legend=True)
                                                h_data_c = [c for c in candidate_meta_cols + ['track_name', 'Observed Hits', 'Pval', 'FDR_qval'] if c in df_sub_plot_c.columns]

                                                fig_c = px.box(
                                                    df_sub_plot_c,
                                                    x=metric_column,
                                                    y=sel_grp_col_ib,
                                                    color=sel_grp_col_ib,
                                                    hover_data=h_data_c,
                                                    template='simple_white',
                                                    height=chart_h_c,
                                                    points=False,
                                                    color_discrete_sequence=px.colors.qualitative.Plotly
                                                )
                                                fig_c.update_traces(
                                                    boxpoints=False,
                                                    pointpos=0,
                                                    jitter=0.25,
                                                    marker=dict(size=4.5, opacity=0.75,
                                                                line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                                )
                                                fig_c = add_bordered_boxplot_points(
                                                    fig_c, df_sub_plot_c, x=metric_column, y=sel_grp_col_ib,
                                                    category_order=list(display_grp_c),
                                                    force_bar=is_single_observation_reference(active_enrich_db),
                                                    settings_key_prefix="t8_unsup_boxplot",
                                                )
                                                if metric_column == "Log2OR":
                                                    fig_c.add_vline(x=0, line_dash="dash", line_color="red", line_width=1.5)

                                                fig_c.update_layout(
                                                    title=dict(
                                                        text=f"<b>Cluster {cid}: {global_factor_ib} across {sel_grp_col_ib}</b>",
                                                        font=dict(size=15)),
                                                    showlegend=True,
                                                    xaxis=dict(side='top', showgrid=True, gridcolor="rgba(200, 200, 200, 0.4)",
                                                               title=fig_c.layout.xaxis.title.text),
                                                    yaxis={
                                                        'categoryorder': 'array',
                                                        'categoryarray': list(reversed(display_grp_sub)),
                                                        'showgrid': False,
                                                        'title': sel_grp_col_ib
                                                    },
                                                    margin=dict(l=160, t=80, b=30, r=30)
                                                )

                                                render_responsive_plotly_chart(
                                                    fig_c, key=f"t8_grp_box_ib_{cid}", viewport_fraction=0.5
                                                )

                                else:
                                    col_map_c = {c.lower(): c for c in df_c.columns}
                                    plot_l_c = 'track_name'
                                    for candidate in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                                        if candidate in col_map_c and not (df_c[col_map_c[candidate]].astype(str).isin(
                                                ["None", "Unknown", "nan", "NaN", ""])).all():
                                            plot_l_c = col_map_c[candidate]
                                            break

                                    df_c[plot_l_c] = df_c[plot_l_c].replace(r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$',
                                                                            value=np.nan, regex=True).fillna(
                                        "Unannotated / Other")
                                    effective_min_non = min_samp_c
                                    if not is_single_observation_reference(active_enrich_db):
                                        effective_min_non = max(effective_min_non, min_box_samples_ib)
                                    counts_non = df_c.groupby(plot_l_c)['track_id'].transform('count')
                                    df_filt_c = df_c[counts_non >= effective_min_non].copy()

                                    if df_filt_c.empty:
                                        st.warning(f"⚠️ No tracks passed the filter (Min Samples={effective_min_non}).")
                                    else:
                                        all_ranked_non = df_filt_c.groupby(plot_l_c)[metric_column].median().sort_values(
                                            ascending=False).index.tolist()
                                        ord_non_c = all_ranked_non[:int(global_topn_ib)]
                                        df_filt_plot_c = df_filt_c[df_filt_c[plot_l_c].isin(ord_non_c)].copy()

                                        df_filt_plot_c[plot_l_c] = pd.Categorical(df_filt_plot_c[plot_l_c],
                                                                                  categories=ord_non_c, ordered=True)
                                        df_filt_plot_c = df_filt_plot_c.sort_values(plot_l_c)

                                        is_agg_c = (
                                            df_filt_plot_c.groupby(plot_l_c)['track_id'].count().max() > 1
                                            and not is_single_observation_reference(active_enrich_db)
                                        )
                                        chart_h_c = categorical_plot_height(len(ord_non_c), has_legend=True)
                                        h_data_c = [c for c in ['Observed Hits', 'Pval', 'FDR_qval'] if
                                                    c in df_filt_plot_c.columns]

                                        if is_agg_c:
                                            fig_c = px.box(
                                                df_filt_plot_c,
                                                x=metric_column,
                                                y=plot_l_c,
                                                color=plot_l_c,
                                                hover_data=h_data_c,
                                                template='simple_white',
                                                height=chart_h_c,
                                                points=False,
                                                color_discrete_sequence=px.colors.qualitative.Plotly
                                            )
                                            fig_c.update_traces(
                                                boxpoints=False,
                                                pointpos=0,
                                                jitter=0.25,
                                                marker=dict(size=4.5, opacity=0.75,
                                                            line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                            )
                                            fig_c = add_bordered_boxplot_points(
                                                fig_c, df_filt_plot_c, x=metric_column, y=plot_l_c,
                                                category_order=list(ord_non_c),
                                                force_bar=is_single_observation_reference(active_enrich_db),
                                                settings_key_prefix="t8_unsup_boxplot",
                                            )
                                        else:
                                            fig_c = px.bar(
                                                df_filt_plot_c,
                                                x=metric_column,
                                                y=plot_l_c,
                                                color=plot_l_c,
                                                hover_data=h_data_c,
                                                orientation='h',
                                                template='simple_white',
                                                height=chart_h_c,
                                                color_discrete_sequence=px.colors.qualitative.Plotly
                                            )
                                            for trace in fig_c.data:
                                                trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                                trace.marker.line.width = 1

                                        fig_c.update_layout(
                                            showlegend=bool(is_agg_c),
                                            yaxis={
                                                'categoryorder': 'array',
                                                'categoryarray': list(reversed(ord_non_c)),
                                                'showgrid': False,
                                                'showline': False
                                            },
                                            xaxis={'side': 'top', 'showgrid': True, 'gridcolor': "rgba(200, 200, 200, 0.4)",
                                                   'showline': False},
                                            margin=dict(l=150, t=80, b=20, r=20)
                                        )

                                        render_responsive_plotly_chart(
                                            fig_c, key=f"t8_nonencode_ib_{cid}", viewport_fraction=0.5
                                        )

                        # =============================================================
                        # 🔍 SECTION I POST-ENRICHMENT: FOCUSED FACTOR MINI-HEATMAP VALIDATION
                        # =============================================================
                        st.divider()
                        st.markdown("#### 📋 Consolidated Cluster Enrichment Results")
                        cluster_display_source = build_enrichment_output(
                            res_df_all.sort_values(
                                by=['Cluster_ID', 'Log2OR'],
                                ascending=[True, False],
                            ),
                            reference_database=active_enrich_db_key,
                        )
                        cluster_display_table = build_enrichment_display_table(
                            cluster_display_source,
                            grouping_column="Cluster",
                            grouping_label="Cluster",
                        )
                        _, cluster_table_download_col = st.columns([3, 1])
                        cluster_table_download_col.download_button(
                            "Download enrichment table (.CSV)",
                            data=cluster_display_table.to_csv(index=False).encode("utf-8"),
                            file_name="PeakSig_context_cluster_enrichment.csv",
                            mime="text/csv",
                            key="t8_download_cluster_enrichment_table",
                            width="stretch",
                            help="Download the complete displayed cluster-enrichment table.",
                        )
                        st.dataframe(
                            cluster_display_table.head(1000).style.format(
                                enrichment_display_formatters(cluster_display_table),
                                na_rep="-",
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                        st.subheader("Factor Co-localization Validation")
                        st.caption(
                            "Plots the complete clustered landscape alongside aggregated driver TFs and, when available, "
                            "a third motif-occurrence/score heatmap with locked locus-rank alignment."
                        )

                        enrich_db_key = st.session_state.get('t8_active_enrich_db')
                        if 'Factor' in res_df_all.columns:
                            enrich_factors_s1 = sorted([
                                str(f) for f in res_df_all['Factor'].dropna().unique()
                                if str(f) not in ["nan", "None", "", "Unannotated"]
                            ])
                        else:
                            enrich_factors_s1 = sorted(res_df_all['track_name'].dropna().astype(str).unique())

                        focus_scope_s1 = render_factor_annotation_scope(
                            res_df_all,
                            key_prefix="t8_s1_factor_scope",
                            enrichment_filter=selected_group_values_ib,
                        )
                        focus_results_s1 = apply_factor_annotation_scope(res_df_all, focus_scope_s1)
                        if not focus_results_s1.empty:
                            factor_field_s1 = (
                                "Factor" if "Factor" in focus_results_s1.columns else "track_name"
                            )
                            enrich_factors_s1 = sorted(
                                str(value)
                                for value in focus_results_s1[factor_field_s1].dropna().unique()
                                if str(value) not in ["nan", "None", "", "Unannotated"]
                            )
                        col_f1, col_f2 = st.columns([2.5, 1.5])
                        with col_f1:
                            ranking_results_s1 = (
                                focus_results_s1 if not focus_results_s1.empty else res_df_all
                            )
                            top_candidates = (
                                ranking_results_s1.groupby(
                                    'Factor' if 'Factor' in ranking_results_s1.columns else 'track_name'
                                )[
                                    metric_column]
                                .median()
                                .sort_values(ascending=False)
                                .index.tolist()
                            )
                            default_focus_s1 = [f for f in top_candidates[:3] if f in enrich_factors_s1]

                            if focus_scope_s1["mode"] == GROUP_ONE_FACTOR:
                                chosen_focus_factors_s1 = [
                                    st.selectbox(
                                        f"Select one factor from {enrich_db_key}:",
                                        options=enrich_factors_s1,
                                        index=(
                                            enrich_factors_s1.index(default_focus_s1[0])
                                            if default_focus_s1
                                            else 0
                                        ),
                                        key="t8_s1_focus_single_factor",
                                        help="Select one factor for annotation-grouped track or percentage display.",
                                    )
                                ]
                            else:
                                chosen_focus_factors_s1 = st.multiselect(
                                    f"Select Transcription Factor(s) from {enrich_db_key}:",
                                    options=enrich_factors_s1,
                                    default=default_focus_s1,
                                    key="t8_s1_focus_factors_select",
                                    select_all=False,
                                    max_selections=10,
                                    help="Select up to ten enriched factors for the aligned co-localization heatmap.",
                                )

                        with col_f2:
                            if focus_scope_s1["grouped"]:
                                focus_display_mode_s1 = (
                                    "Track Overlap Rate (%)"
                                    if focus_scope_s1["display"] == ANNOTATION_OVERLAP
                                    else "Binary (≥1 Overlap)"
                                )
                                st.caption("The grouped-annotation display mode is selected above.")
                            else:
                                focus_display_mode_s1 = st.radio(
                                    "Aggregated TF Plot Mode:",
                                    options=["Track Overlap Rate (%)", "Binary (≥1 Overlap)"],
                                    index=0,
                                    key="t8_s1_focus_mode_radio",
                                    help="Show the percentage of factor tracks overlapping each locus or reduce it to binary presence."
                                )

                        if chosen_focus_factors_s1 and enrich_db_key:
                            ordered_peaks_s1 = tuple(proto_df['locus_id'].tolist())
                            motif_mat_s1, motif_mode_s1 = render_focused_motif_overlay(
                                list(ordered_peaks_s1), key_prefix="t8_s1_motif"
                            )

                            with st.spinner(
                                    f"Querying {len(chosen_focus_factors_s1)} TF overlaps from {enrich_db_key}..."):
                                sub_mat_s1, col_facs_s1 = get_external_factor_matrix(
                                    db_key=enrich_db_key,
                                    ordered_loci=ordered_peaks_s1,
                                    selected_factors=tuple(chosen_focus_factors_s1),
                                    annotation_column=str(focus_scope_s1["annotation_column"] or ""),
                                    annotation_values=tuple(focus_scope_s1["categories"]),
                                    grouped_annotation=(
                                        str(focus_scope_s1["annotation_column"] or "")
                                        if focus_scope_s1["grouped"]
                                        else ""
                                    ),
                                    grouped_display=str(focus_scope_s1["display"] or ""),
                                )

                            displayed_focus_s1 = (
                                list(sub_mat_s1.columns)
                                if focus_scope_s1["grouped"] and len(sub_mat_s1.columns)
                                else chosen_focus_factors_s1
                            )
                            focus_values_are_percent_s1 = bool(
                                sub_mat_s1.attrs.get("preaggregated_percent", False)
                            )
                            focus_column_groups_s1 = list(
                                sub_mat_s1.attrs.get("column_groups", [])
                            ) or None

                            s1_clusters = proto_df['cluster'].to_numpy()
                            uniq_c_s1 = np.unique(s1_clusters)
                            n_c_s1 = len(uniq_c_s1)

                            set1_cmap_s1 = plt.get_cmap('Set1')
                            s1_hex_list = [matplotlib.colors.to_hex(set1_cmap_s1(i)) for i in range(9)]
                            if n_c_s1 > 9:
                                set2_cmap_s1 = plt.get_cmap('Dark2')
                                s1_hex_list += [matplotlib.colors.to_hex(set2_cmap_s1(i)) for i in range(8)]

                            cluster_hex_map_s1 = {
                                c_val: ("#CBD5E1" if c_val == 0 else s1_hex_list[(int(c_val) - 1) % len(s1_hex_list)])
                                for c_val in uniq_c_s1
                            }

                            cluster_color_map_s1 = []
                            for i, c_val in enumerate(uniq_c_s1):
                                c_col = cluster_hex_map_s1[c_val]
                                cluster_color_map_s1.extend([[i / n_c_s1, c_col], [(i + 1) / n_c_s1, c_col]])

                            cluster_to_idx_s1 = {c: i for i, c in enumerate(uniq_c_s1)}
                            row_clusters_s1 = [cluster_to_idx_s1[c] for c in s1_clusters]

                            cluster_centers_s1 = []
                            for c_val in uniq_c_s1:
                                c_idx_arr = np.where(s1_clusters == c_val)[0]
                                if len(c_idx_arr) > 0:
                                    cluster_centers_s1.append({
                                        'cluster': c_val,
                                        'center': float(np.mean(c_idx_arr)),
                                        'text': f"C{c_val}" if c_val != 0 else "0"
                                    })

                            # Safe session retrieval of ordered columns
                            ordered_active_cols = st.session_state.get('t8_ordered_samples')
                            if not ordered_active_cols:
                                cached_fig = st.session_state.get('t8_heatmap_fig')
                                if cached_fig and len(cached_fig.data) >= 1 and hasattr(cached_fig.data[0], 'customdata') and cached_fig.data[0].customdata is not None:
                                    ordered_active_cols = [str(item[0]) for item in cached_fig.data[0].customdata[0]]
                                else:
                                    ordered_active_cols = list(mat_active.columns)

                            ordered_active_cols = [c for c in ordered_active_cols if c in mat_active.columns]
                            main_mat_ordered = mat_active.reindex(index=list(ordered_peaks_s1), columns=ordered_active_cols).fillna(0).astype(int)

                            meta_clean_facet_s1 = meta_df.drop_duplicates(subset=["track_name"]).copy()
                            meta_clean_facet_s1["clean_track"] = meta_clean_facet_s1["track_name"].astype(str).str.strip().str.replace(clean_pat, "", regex=True)
                            clean_facet_map = meta_clean_facet_s1.set_index("clean_track")[chosen_meta_col_s1].to_dict()
                            exact_facet_map = meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[chosen_meta_col_s1].to_dict()

                            main_groups_list = []
                            for c in ordered_active_cols:
                                c_clean = pd.Series([c]).astype(str).str.strip().str.replace(clean_pat, "", regex=True).iloc[0]
                                main_groups_list.append(clean_facet_map.get(c_clean, exact_facet_map.get(c, "Unannotated")))

                            fig_faceted_s1 = generate_combined_landscape_with_mini_hm(
                                main_mat_df=main_mat_ordered,
                                main_col_groups=main_groups_list,
                                main_group_col_name=chosen_meta_col_s1,
                                tf_sub_mat=sub_mat_s1,
                                tf_col_factors=col_facs_s1,
                                ordered_loci=list(ordered_peaks_s1),
                                selected_factors=displayed_focus_s1,
                                heatmap_mode=focus_display_mode_s1,
                                row_clusters_or_classes=row_clusters_s1,
                                row_color_map=cluster_color_map_s1,
                                cluster_centers=cluster_centers_s1,
                                title_suffix=f"Clustered by Accessibility vs. {enrich_db_key}",
                                motif_mat_df=motif_mat_s1,
                                motif_display_mode=motif_mode_s1,
                                tf_values_are_percent=focus_values_are_percent_s1,
                                tf_column_groups=focus_column_groups_s1,
                                omit_static_hover=True,
                                column_label_font_size=CONTEXT_HEATMAP_COLUMN_FONT_SIZE,
                            )

                            render_adaptive_heatmap(
                                fig_faceted_s1,
                                key="t8_faceted_s1_plot",
                                prefer_tilesig=True,
                            )
                            summary_mat_s1 = (
                                aggregate_matrix_by_annotation(sub_mat_s1)
                                if focus_scope_s1["grouped"]
                                else sub_mat_s1
                            )
                            summary_factors_s1 = (
                                list(summary_mat_s1.columns)
                                if focus_scope_s1["grouped"]
                                else displayed_focus_s1
                            )
                            summary_labels_s1 = (
                                list(summary_mat_s1.columns)
                                if focus_scope_s1["grouped"]
                                else col_facs_s1
                            )
                            st.plotly_chart(
                                apply_black_plot_text(
                                    generate_factor_overlap_by_group(
                                        tf_sub_mat=summary_mat_s1,
                                        tf_col_factors=summary_labels_s1,
                                        selected_factors=summary_factors_s1,
                                        row_groups=row_clusters_s1,
                                        row_color_map=cluster_color_map_s1,
                                        group_centers=cluster_centers_s1,
                                        group_title="Cluster",
                                        values_are_percent=bool(focus_scope_s1["grouped"]),
                                    )
                                ),
                                width="stretch",
                                key="t8_s1_factor_group_summary",
                            )


        # =====================================================================
        # SECTION II EXPANDER: SUPERVISED TESTING
        # =====================================================================
        if analysis_workflow == "Supervised two-group specificity":
            st.caption(
                "Partitions the reference matrix columns into a specific Target Cohort "
                "(e.g., Prostate) and a Background Cohort (e.g., All Other Tissues). "
                "Performs vectorized 2×2 Pearson's χ² contingency table tests with "
                "Yates' continuity correction."
            )
            filter_panel_s2, display_panel_s2 = st.columns(2, vertical_alignment="top")
            with filter_panel_s2:
                with st.container(border=True):
                    st.markdown("##### Annotation & Factor Filtering")
                    if "Factor" in meta_df.columns:
                        retained_track_names_s2 = set(mat_base.columns)
                        meta_retained_s2 = meta_df[meta_df["track_name"].isin(retained_track_names_s2)]
                        raw_factors_s2 = sorted([str(f) for f in meta_retained_s2["Factor"].dropna().unique() if
                                                 str(f) not in ["nan", "None", "", "NA"]])
                        factor_options_s2 = ["ALL Factors"] + raw_factors_s2
                        h3k27ac_idx_s2 = next((i for i, f in enumerate(factor_options_s2) if f.lower() == "h3k27ac"), 0)
                        selected_factor_s2 = st.selectbox(
                            "Target Epigenetic Factor:",
                            options=factor_options_s2,
                            index=h3k27ac_idx_s2,
                            key="t8_s2_factor_filter",
                            help="Restrict supervised testing to one epigenetic factor, or retain all factors."
                        )
                    else:
                        selected_factor_s2 = "ALL Factors"
                        st.info("ℹ️ Database has no 'Factor' metadata column.")

                    default_meta_idx_s2 = _default_primary_grouping_index(
                        candidate_meta_cols,
                        active_db_key,
                        fallback="level_1_system",
                    )
                    chosen_meta_col_s2 = st.selectbox(
                        "Primary Grouping Annotation Field:",
                        options=candidate_meta_cols,
                        index=default_meta_idx_s2,
                        key=f"t8_s2_meta_col_v2::{active_db_key}::{selected_factor_s2}",
                        help="Annotation used to define the target and background cohorts."
                    )
            with display_panel_s2:
                with st.container(border=True):
                    (
                        heatmap_min_overlaps,
                        heatmap_max_rows,
                        heatmap_max_columns,
                        heatmap_column_strategy,
                    ) = render_heatmap_display_limits()

            if selected_factor_s2 != "ALL Factors":
                valid_tracks_s2 = meta_df[meta_df["Factor"].astype(str) == selected_factor_s2]["track_name"].dropna().unique()
                kept_cols_s2 = [c for c in mat_base.columns if c in valid_tracks_s2]
                mat_filt_s2 = mat_base[kept_cols_s2].copy()
                if drop_zeros:
                    mat_filt_s2 = mat_filt_s2[mat_filt_s2.sum(axis=1) > 0]
            else:
                mat_filt_s2 = mat_base.copy()

            st.success(
                f"🏷️ **Active Configuration:** Grouping Field: `{chosen_meta_col_s2}` | Target Factor Filter: `{selected_factor_s2}` | Active Dimensions: `{mat_filt_s2.shape[0]:,}` loci × `{mat_filt_s2.shape[1]:,}` tracks"
            )

            if mat_filt_s2.empty:
                st.warning("⚠️ No tracks or loci remained with current factor selection. Please select 'ALL Factors'.")
            else:
                meta_subset_s2 = meta_df[meta_df["track_name"].isin(mat_filt_s2.columns)].drop_duplicates(subset=["track_name"])
                if chosen_meta_col_s2 in meta_subset_s2.columns:
                    available_tissues_s2 = sorted([
                        str(x) for x in meta_subset_s2[chosen_meta_col_s2].dropna().unique()
                        if str(x) not in ["nan", "None", "", "NA"]
                    ])
                else:
                    available_tissues_s2 = []

                if not available_tissues_s2:
                    st.warning(
                        f"⚠️ No active categories found in column '{chosen_meta_col_s2}'. Select another grouping field.")
                else:
                    default_target_selection = []
                    if available_tissues_s2:
                        h3k27ac_match = [t for t in available_tissues_s2 if str(t).lower() == "h3k27ac"]
                        default_target_selection = [h3k27ac_match[0]] if h3k27ac_match else [available_tissues_s2[0]]

                    c_g1, c_g2 = st.columns(2)
                    with c_g1:
                        target_tissues = st.multiselect(
                            "Group 1 (Target / Categories):",
                            options=available_tissues_s2,
                            default=default_target_selection,
                            key="t8_group1_select",
                            help="Annotation categories treated as the target cohort in the supervised comparison."
                        )
                    with c_g2:
                        bg_mode = st.selectbox(
                            "Group 2 (Background Comparison):",
                            options=["All Other", "Custom Selected"],
                            index=0,
                            key="t8_bg_mode",
                            help="Compare the target with every remaining category or a custom background subset."
                        )
                        bg_tissues = []
                        if bg_mode == "Custom Selected":
                            bg_options = [t for t in available_tissues_s2 if t not in target_tissues]
                            bg_tissues = st.multiselect(
                                "Select Background:",
                                options=bg_options,
                                key="t8_group2_select",
                                help="Annotation categories included in the custom background cohort."
                            )

                    col_sort, col_btn = st.columns([2, 1])
                    with col_sort:
                        order_metric_options = ["diff_frac", "fdr", "log2_or", "p_value"]
                        order_by = st.selectbox(
                            "Sort Table Records By:",
                            options=order_metric_options,
                            index=0,
                            format_func=lambda x: {
                                "diff_frac": "diff_frac (Delta % Difference)",
                                "fdr": "fdr (FDR Significance)",
                                "log2_or": "log2_or (Log2 Odds Ratio)",
                                "p_value": "p_value (Raw P-Value)"
                            }.get(x, x),
                            key="t8_order_by",
                            help="Metric used to rank loci in the supervised results table and landscape."
                        )
                    with col_btn:
                        st.write("")
                        st.write("")
                        run_fisher_clicked = st.button(
                            "📊 Calculate Significance",
                            type="primary",
                            key="t8_run_fisher",
                        ) or st.session_state.pop("t8_example_pending_fisher", False)

                    if run_fisher_clicked:
                        if not target_tissues:
                            st.error("⚠️ Please select at least one target category for Group 1.")
                        elif bg_mode == "Custom Selected" and not bg_tissues:
                            st.error("⚠️ Please select at least one background category for Group 2.")
                        else:
                            with st.spinner("Computing vectorized contingency tests and Benjamini-Hochberg FDR..."):
                                meta_clean_f = meta_df.drop_duplicates(subset=["track_name"]).copy()
                                meta_clean_f["clean_track"] = meta_clean_f["track_name"].astype(str).str.strip().str.replace(clean_pat, "", regex=True)
                                clean_lookup_f = meta_clean_f.set_index("clean_track")[chosen_meta_col_s2].to_dict()
                                exact_lookup_f = meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[chosen_meta_col_s2].to_dict()

                                col_tissues_list = []
                                for c in mat_filt_s2.columns:
                                    c_clean = pd.Series([c]).astype(str).str.strip().str.replace(clean_pat, "", regex=True).iloc[0]
                                    col_tissues_list.append(clean_lookup_f.get(c_clean, exact_lookup_f.get(c, np.nan)))
                                col_tissues_f = pd.Series(col_tissues_list, index=mat_filt_s2.columns)
                                n_g1 = int(col_tissues_f.isin(target_tissues).sum())

                                if bg_mode == "All Other":
                                    n_g2 = int((~col_tissues_f.isin(target_tissues) & col_tissues_f.notna()).sum())
                                else:
                                    n_g2 = int(col_tissues_f.isin(bg_tissues or []).sum())

                                if n_g1 == 0 or n_g2 == 0:
                                    st.warning(
                                        f"⚠️ Insufficient tracks mapped under annotation field **'{chosen_meta_col_s2}'**:\n\n"
                                        f"- **Group 1 (Target)**: {n_g1} tracks found for `{target_tissues}`\n"
                                        f"- **Group 2 (Background)**: {n_g2} tracks found\n\n"
                                        f"💡 *Tip:* Check if `{target_tissues}` belongs to another annotation field rather than `{chosen_meta_col_s2}`."
                                    )
                                else:
                                    with UsageRun("gwas"):
                                        fisher_started_s2 = time.perf_counter()
                                        spec_res = run_gwas_specificity_test(
                                            mat_filt_s2, meta_df, target_tissues, bg_mode, bg_tissues, chosen_meta_col_s2
                                        )
                                        spec_res = _add_supervised_significance_class(spec_res)
                                        ascending = order_by in ["fdr", "p_value"]
                                        st.session_state["t8_fisher_res"] = spec_res.sort_values(by=order_by, ascending=ascending)
                                        st.session_state["t8_target_tissues_cached"] = target_tissues
                                        st.session_state["t8_bg_mode_cached"] = bg_mode
                                        st.session_state["t8_supervised_revision"] += 1
                                        st.session_state["t8_supervised_order_cache"] = None
                                        st.session_state["t8_supervised_matrix_cache"] = None
                                        st.session_state["t8_supervised_distribution_cache"] = None
                                        st.session_state["t8_s2_coloc_applied_config"] = None
                                        st.session_state["t8_supervised_timings"] = {
                                            "statistics": time.perf_counter() - fisher_started_s2,
                                        }

                    if st.session_state.get("t8_fisher_res") is not None:
                        res_df = st.session_state["t8_fisher_res"]
                        if "Significance_Class" not in res_df.columns:
                            res_df = _add_supervised_significance_class(res_df)
                            st.session_state["t8_fisher_res"] = res_df
                        cached_g1 = st.session_state.get("t8_target_tissues_cached", target_tissues)
                        cached_bg = st.session_state.get("t8_bg_mode_cached", bg_mode)

                        st.markdown("---")
                        st.markdown("### 🗺️ Target vs. Background Epigenetic Specificity")

                        st.success(
                            f"🏷️ **Active Configuration:** Grouping Field: `{chosen_meta_col_s2}` | "
                            f"Target Factor Filter: `{selected_factor_s2}` | "
                            f"Target Cohort: `{', '.join(cached_g1)}` | "
                            f"Background: `{cached_bg}`"
                        )

                        col_met1, col_met2, col_met3, col_met4 = st.columns(4)
                        n_tot = len(res_df)
                        n_tgt = (res_df["Significance_Class"] == "Significant in Target").sum()
                        n_bg = (res_df["Significance_Class"] == "Significant in Background").sum()
                        n_ns = (res_df["Significance_Class"] == "Not Significant").sum()

                        col_met1.metric("Total Loci Evaluated", f"{n_tot:,}")
                        col_met2.metric("Significant in Target", f"{n_tgt:,}", f"{(n_tgt / max(1, n_tot)) * 100:.1f}%")
                        col_met3.metric("Significant in Background", f"{n_bg:,}", f"{(n_bg / max(1, n_tot)) * 100:.1f}%")
                        col_met4.metric("Not Significant", f"{n_ns:,}", f"{(n_ns / max(1, n_tot)) * 100:.1f}%")

                        # VIEW 1: SUPERVISED BINARY LANDSCAPE HEATMAP
                        st.markdown("#### 1. Supervised Binary Landscape Heatmap")
                        st.caption(
                            f"Rows are ordered by statistical class (Target $\\rightarrow$ Background $\\rightarrow$ Not Sig); "
                            f"columns are grouped strictly by **{chosen_meta_col_s2}**."
                        )

                        class_order = ["Significant in Target", "Significant in Background", "Not Significant"]
                        class_colors = {
                            "Significant in Target": SUPERVISED_TARGET_COLOR,
                            "Significant in Background": SUPERVISED_BACKGROUND_COLOR,
                            "Not Significant": SUPERVISED_NOT_SIGNIFICANT_COLOR,
                        }

                        supervised_revision_s2 = int(st.session_state["t8_supervised_revision"])
                        display_signature_s2 = (
                            supervised_revision_s2,
                            str(chosen_meta_col_s2),
                            str(selected_factor_s2),
                            tuple(str(value) for value in cached_g1),
                            str(cached_bg),
                        )
                        order_cache_s2 = st.session_state.get("t8_supervised_order_cache")
                        if order_cache_s2 is None or order_cache_s2.get("signature") != display_signature_s2:
                            order_started_s2 = time.perf_counter()
                            df_tgt_sub = res_df[
                                res_df["Significance_Class"] == "Significant in Target"
                            ].sort_values("diff_frac", ascending=False)
                            df_bg_sub = res_df[
                                res_df["Significance_Class"] == "Significant in Background"
                            ].sort_values("diff_frac", ascending=True)
                            df_ns_sub = res_df[
                                res_df["Significance_Class"] == "Not Significant"
                            ].sort_values("fdr", ascending=True)
                            ordered_super_df = (
                                pd.concat([df_tgt_sub, df_bg_sub, df_ns_sub], ignore_index=True)
                                .drop_duplicates(subset=["locus"], keep="first")
                            )
                            valid_loci_mask = ordered_super_df["locus"].isin(mat_filt_s2.index)
                            ordered_super_df = ordered_super_df[valid_loci_mask].reset_index(drop=True)
                            order_cache_s2 = {
                                "signature": display_signature_s2,
                                "ordered_super_df": ordered_super_df,
                                "seconds": time.perf_counter() - order_started_s2,
                            }
                            st.session_state["t8_supervised_order_cache"] = order_cache_s2
                        ordered_super_df = order_cache_s2["ordered_super_df"]
                        st.session_state["t8_supervised_timings"]["ordering"] = order_cache_s2["seconds"]

                        if ordered_super_df.empty:
                            st.warning(
                                "⚠️ None of the evaluated loci are present in the currently filtered matrix. Please relax factor selection.")
                        else:
                            ordered_super_loci = ordered_super_df["locus"].tolist()
                            ordered_super_classes = ordered_super_df["Significance_Class"].tolist()

                            meta_clean_s2 = meta_df.drop_duplicates(subset=["track_name"]).copy()
                            meta_clean_s2["clean_track"] = meta_clean_s2["track_name"].astype(str).str.strip().str.replace(clean_pat, "", regex=True)
                            clean_lookup_s2 = meta_clean_s2.set_index("clean_track")[chosen_meta_col_s2].to_dict()
                            exact_lookup_s2 = meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[chosen_meta_col_s2].to_dict()

                            col_meta_series_list_s2 = []
                            for c in mat_filt_s2.columns:
                                c_clean = pd.Series([c]).astype(str).str.strip().str.replace(clean_pat, "", regex=True).iloc[0]
                                col_meta_series_list_s2.append(clean_lookup_s2.get(c_clean, exact_lookup_s2.get(c, "Unannotated")))
                            col_meta_series_s2 = _normalize_grouping_annotations(
                                col_meta_series_list_s2,
                                mat_filt_s2.columns,
                            )

                            all_groups_s2 = sorted(
                                [
                                    group
                                    for group in col_meta_series_s2.unique().tolist()
                                    if group != "Unannotated"
                                ],
                                key=str.casefold,
                            )
                            target_groups_s2 = [group for group in all_groups_s2 if group in set(cached_g1)]
                            if cached_bg == "Custom Selected":
                                selected_background_s2 = set(st.session_state.get("t8_group2_select", []))
                                background_groups_s2 = [
                                    group for group in all_groups_s2 if group in selected_background_s2
                                ]
                            else:
                                background_groups_s2 = [
                                    group for group in all_groups_s2 if group not in set(cached_g1)
                                ]
                            unique_groups_s2 = target_groups_s2 + background_groups_s2
                            if not unique_groups_s2:
                                unique_groups_s2 = ["Unannotated"]

                            ordered_samples_s2 = []
                            for grp in unique_groups_s2:
                                grp_tracks = col_meta_series_s2[col_meta_series_s2 == grp].index.tolist()
                                ordered_samples_s2.extend(grp_tracks)

                            if not ordered_samples_s2:
                                ordered_samples_s2 = list(mat_filt_s2.columns)

                            matrix_signature_s2 = display_signature_s2 + (
                                int(heatmap_min_overlaps),
                                int(heatmap_max_rows),
                                int(heatmap_max_columns),
                                str(heatmap_column_strategy),
                                tuple(str(column) for column in ordered_samples_s2),
                            )
                            matrix_cache_s2 = st.session_state.get("t8_supervised_matrix_cache")
                            if matrix_cache_s2 is None or matrix_cache_s2.get("signature") != matrix_signature_s2:
                                matrix_started_s2 = time.perf_counter()
                                ordered_counts_s2 = binary_overlap_counts(
                                    mat_filt_s2, ordered_samples_s2
                                ).reindex(ordered_super_loci)
                                ordered_bin_s2_plot, super_row_positions, super_plot_columns = subset_heatmap_matrix(
                                    mat_filt_s2,
                                    col_meta_series_s2,
                                    min_row_overlaps=int(heatmap_min_overlaps),
                                    max_rows=int(heatmap_max_rows),
                                    max_columns=int(heatmap_max_columns),
                                    column_strategy=heatmap_column_strategy,
                                    row_groups=ordered_super_classes,
                                    max_cells=CONTEXT_HEATMAP_MAX_CELLS,
                                    row_counts=ordered_counts_s2,
                                    ordered_columns=ordered_samples_s2,
                                )
                                matrix_cache_s2 = {
                                    "signature": matrix_signature_s2,
                                    "matrix": ordered_bin_s2_plot,
                                    "row_positions": super_row_positions,
                                    "columns": super_plot_columns,
                                    "seconds": time.perf_counter() - matrix_started_s2,
                                }
                                st.session_state["t8_supervised_matrix_cache"] = matrix_cache_s2
                            ordered_bin_s2_plot = matrix_cache_s2["matrix"]
                            super_row_positions = matrix_cache_s2["row_positions"]
                            super_plot_columns = matrix_cache_s2["columns"]
                            st.session_state["t8_supervised_timings"]["matrix_subset"] = matrix_cache_s2["seconds"]
                            ordered_super_classes_plot = np.asarray(ordered_super_classes)[super_row_positions].tolist()
                            ordered_super_loci_plot = np.asarray(ordered_super_loci)[super_row_positions].tolist()
                            if ordered_bin_s2_plot.empty:
                                st.warning("No loci meet the heatmap minimum-overlap threshold. Statistical results and downloads remain complete.")
                            requested_plot_columns_s2 = min(len(ordered_samples_s2), int(heatmap_max_columns))
                            if len(super_plot_columns) < requested_plot_columns_s2:
                                st.info(
                                    f"The heatmap shows {len(super_plot_columns):,} of {requested_plot_columns_s2:,} requested tracks "
                                    "to keep the display within its memory limit. Analysis results are unchanged."
                                )

                            class_to_idx = {c: i for i, c in enumerate(class_order)}
                            row_class_indices = np.array([class_to_idx[c] for c in ordered_super_classes_plot])
                            class_color_map = []
                            for i, c_name in enumerate(class_order):
                                c_hex = class_colors[c_name]
                                class_color_map.extend([[i / 3.0, c_hex], [(i + 1) / 3.0, c_hex]])

                            ordered_samples_s2_plot = list(super_plot_columns)
                            sample_groups_s2 = [col_meta_series_s2.get(c, "Unannotated") for c in ordered_samples_s2_plot]
                            sample_cohorts_s2 = [
                                "Target" if group in set(cached_g1) else "Background"
                                for group in sample_groups_s2
                            ]

                            # Add one deliberately empty display column between the
                            # target and background cohorts. The analysis matrix and
                            # downloads remain unchanged.
                            ordered_bin_s2_display = ordered_bin_s2_plot
                            target_column_count_s2 = sum(cohort == "Target" for cohort in sample_cohorts_s2)
                            if 0 < target_column_count_s2 < len(ordered_samples_s2_plot):
                                ordered_bin_s2_display = ordered_bin_s2_plot.copy(deep=False)
                                gap_width_s2 = min(4, max(1, int(round(len(ordered_samples_s2_plot) * 0.01))))
                                for gap_offset_s2 in range(gap_width_s2):
                                    gap_name_s2 = f"__Target_Background_Gap_{gap_offset_s2}__"
                                    gap_position_s2 = target_column_count_s2 + gap_offset_s2
                                    ordered_bin_s2_display.insert(
                                        gap_position_s2, gap_name_s2,
                                        np.full(len(ordered_bin_s2_display), np.nan, dtype=np.float32),
                                    )
                                    ordered_samples_s2_plot.insert(gap_position_s2, gap_name_s2)
                                    sample_groups_s2.insert(gap_position_s2, "Gap")
                                    sample_cohorts_s2.insert(gap_position_s2, "Gap")

                            n_cols_s2 = len(ordered_samples_s2_plot)
                            n_groups_s2 = max(1, len(unique_groups_s2))
                            group_hex_s2 = top_annotation_colors(n_groups_s2)
                            group_to_idx_s2 = {g: i for i, g in enumerate(unique_groups_s2)}
                            col_group_indices_s2 = np.array([[
                                group_to_idx_s2.get(g, np.nan) for g in sample_groups_s2
                            ]])
                            cohort_indices_s2 = np.array([[
                                0 if cohort == "Target" else (1 if cohort == "Background" else np.nan)
                                for cohort in sample_cohorts_s2
                            ]])

                            col_color_map_s2 = []
                            for i in range(n_groups_s2):
                                col_color_map_s2.extend([[i / n_groups_s2, group_hex_s2[i]], [(i + 1) / n_groups_s2, group_hex_s2[i]]])

                            x_coords_s2 = [str(track) for track in ordered_samples_s2_plot]
                            y_coords_s2 = [str(locus) for locus in ordered_super_loci_plot]

                            fig_super_heat = make_subplots(
                                rows=2, cols=2,
                                row_heights=[0.075, 0.925],
                                column_widths=[0.04, 0.96],
                                shared_xaxes=True,
                                # Synchronize the left statistical-class strip
                                # with the main heatmap during interactive zoom.
                                shared_yaxes="rows",
                                horizontal_spacing=0.015,
                                vertical_spacing=0.012
                            )

                            fig_super_heat.add_trace(go.Heatmap(
                                z=col_group_indices_s2,
                                x=x_coords_s2,
                                y=[chosen_meta_col_s2],
                                colorscale=col_color_map_s2,
                                zmin=-0.5,
                                zmax=n_groups_s2 - 0.5,
                                showscale=False,
                                customdata=np.array([[ordered_samples_s2_plot[j], sample_groups_s2[j]] for j in range(n_cols_s2)]).reshape(1,
                                                                                                                                      n_cols_s2,
                                                                                                                                      2),
                                hovertemplate=f"<b>Track:</b> %{{customdata[0]}}<br><b>{chosen_meta_col_s2}:</b> %{{customdata[1]}}<extra></extra>"
                            ), row=1, col=2)

                            fig_super_heat.add_trace(go.Heatmap(
                                z=cohort_indices_s2,
                                x=x_coords_s2,
                                y=["Target / Background"],
                                colorscale=[
                                    [0.0, SUPERVISED_TARGET_COLOR],
                                    [0.499, SUPERVISED_TARGET_COLOR],
                                    [0.5, SUPERVISED_BACKGROUND_COLOR],
                                    [1.0, SUPERVISED_BACKGROUND_COLOR],
                                ],
                                zmin=0,
                                zmax=1,
                                showscale=False,
                                customdata=np.array([sample_cohorts_s2]),
                                hovertemplate="<b>Cohort:</b> %{customdata}<extra></extra>",
                            ), row=1, col=2)

                            fig_super_heat.add_trace(go.Heatmap(
                                z=row_class_indices.reshape(-1, 1),
                                x=["Class"],
                                y=y_coords_s2,
                                colorscale=class_color_map,
                                zmin=-0.5,
                                zmax=len(class_order) - 0.5,
                                showscale=False,
                                hoverinfo="text",
                                text=[f"<b>{c}</b>" for c in ordered_super_classes_plot],
                                hovertemplate="%{text}<extra></extra>"
                            ), row=2, col=1)

                            fig_super_heat.add_trace(go.Heatmap(
                                z=ordered_bin_s2_display.values,
                                x=x_coords_s2,
                                y=y_coords_s2,
                                colorscale=[[0.0, '#EAECEF'], [0.5, '#EAECEF'], [0.5, '#1B365D'], [1.0, '#1B365D']],
                                showscale=False,
                                hovertemplate=(
                                    "<b>Track:</b> %{x}<br>"
                                    "<b>Locus:</b> %{y}<br>"
                                    "<b>Overlap state:</b> %{z}<extra></extra>"
                                )
                            ), row=2, col=2)

                            add_row_group_gaps(
                                fig_super_heat,
                                ordered_super_classes_plot,
                                axis_pairs=((3, 3), (4, 4)),
                            )

                            class_short_labels_s2 = {
                                "Significant in Target": "Target",
                                "Significant in Background": "BG",
                                "Not Significant": "NS",
                            }
                            classes_array_s2 = np.asarray(ordered_super_classes_plot)
                            for class_name_s2 in class_order:
                                class_positions_s2 = np.flatnonzero(classes_array_s2 == class_name_s2)
                                if len(class_positions_s2) == 0:
                                    continue
                                center_position_s2 = int(class_positions_s2[len(class_positions_s2) // 2])
                                fig_super_heat.add_annotation(
                                    xref="x3",
                                    yref="y3",
                                    x="Class",
                                    y=y_coords_s2[center_position_s2],
                                    text=f"<b>{class_short_labels_s2[class_name_s2]}</b>",
                                    showarrow=False,
                                    font=dict(size=10, color="#FFFFFF"),
                                    xanchor="center",
                                    yanchor="middle",
                                )

                            for i, g_val in enumerate(unique_groups_s2):
                                fig_super_heat.add_trace(go.Scatter(
                                    x=[None], y=[None], mode='markers',
                                    marker=dict(
                                        size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                        symbol='square',
                                        color=group_hex_s2[i],
                                    ),
                                    name=g_val, legendgroup="Group",
                                    legendgrouptitle_text=chosen_meta_col_s2,
                                    legendgrouptitle_font=dict(
                                        color="#111111",
                                        size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                                    ),
                                    showlegend=True
                                ))

                            for cohort_name, cohort_color in (
                                ("Target", SUPERVISED_TARGET_COLOR),
                                ("Background", SUPERVISED_BACKGROUND_COLOR),
                            ):
                                fig_super_heat.add_trace(go.Scatter(
                                    x=[None], y=[None], mode='markers',
                                    marker=dict(
                                        size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                        symbol='square',
                                        color=cohort_color,
                                    ),
                                    name=cohort_name, legendgroup="Cohort",
                                    legendgrouptitle_text="Analysis cohort",
                                    legendgrouptitle_font=dict(
                                        color="#111111",
                                        size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                                    ),
                                    showlegend=True,
                                ))

                            for c_name in class_order:
                                fig_super_heat.add_trace(go.Scatter(
                                    x=[None], y=[None], mode='markers',
                                    marker=dict(
                                        size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                        symbol='square',
                                        color=class_colors[c_name],
                                    ),
                                    name=c_name, legendgroup="Class",
                                    legendgrouptitle_text="Statistical Class",
                                    legendgrouptitle_font=dict(
                                        color="#111111",
                                        size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                                    ),
                                    showlegend=True
                                ))

                            fig_super_heat.add_trace(go.Scatter(
                                x=[None], y=[None], mode='markers',
                                marker=dict(
                                    size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                    symbol='square',
                                    color='#1B365D',
                                ),
                                name="1 (yes)", legendgroup="Overlap state",
                                legendgrouptitle_text="Overlap state",
                                legendgrouptitle_font=dict(
                                    color="#111111",
                                    size=CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                                ),
                                showlegend=True
                            ))
                            fig_super_heat.add_trace(go.Scatter(
                                x=[None], y=[None], mode='markers',
                                marker=dict(
                                    size=CONTEXT_HEATMAP_LEGEND_MARKER_SIZE,
                                    symbol='square',
                                    color='#EAECEF',
                                    line=dict(color='#CBD5E1', width=1),
                                ),
                                name="0 (no)", legendgroup="Overlap state",
                                showlegend=True
                            ))

                            truncated_x_ticks_s2 = [
                                "" if name.startswith("__Target_Background_Gap_") else (
                                    f"{name[:10]}...{name[-7:]}" if len(name) > 20 else name
                                )
                                for name in ordered_samples_s2_plot
                            ]

                            fig_super_heat.update_layout(
                                title=dict(
                                    text=(
                                        f"<b>Supervised Binary Landscape (Target vs. Background)</b> ({len(ordered_super_loci_plot):,} of {len(ordered_super_loci):,} Loci)<br>"
                                        f"<sup><b>Grouping Field:</b> {chosen_meta_col_s2} | <b>Target Factor:</b> {selected_factor_s2}</sup>"
                                    ),
                                    font=dict(
                                        size=CONTEXT_HEATMAP_TITLE_FONT_SIZE,
                                        color="#111111",
                                    )
                                ),
                                xaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
                                xaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
                                xaxis3=dict(showticklabels=False, fixedrange=True),
                                xaxis4=dict(side='bottom', tickangle=-45, tickmode='array', tickvals=x_coords_s2,
                                            ticktext=truncated_x_ticks_s2, showticklabels=n_cols_s2 <= 25,
                                            tickfont=dict(color="#222222", size=9)),
                                yaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
                                yaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
                                yaxis3=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed'),
                                yaxis4=dict(showticklabels=False, showgrid=False, zeroline=False, autorange='reversed',
                                            title=None),
                                height=650,
                                margin=dict(l=40, t=70, b=120, r=300),
                                template="plotly_white",
                                paper_bgcolor='white',
                                plot_bgcolor='white',
                                legend=dict(
                                    y=1.0,
                                    x=1.02,
                                    yanchor="top",
                                    xanchor="left",
                                    font=dict(
                                        size=CONTEXT_HEATMAP_LEGEND_FONT_SIZE,
                                        color="#222222",
                                    ),
                                    bgcolor="rgba(255, 255, 255, 0.95)",
                                    bordercolor="#E0E0E0",
                                    borderwidth=1
                                )
                            )

                            # Render directly in the page flow. A fixed-height Streamlit
                            # container adds a second vertical scrollbar around Plotly's
                            # supervised landscape without providing useful clipping.
                            heatmap_render_started_s2 = time.perf_counter()
                            render_adaptive_heatmap(
                                fig_super_heat,
                                key="t8_super_heat_fig",
                                prefer_tilesig=True,
                                cache_token=("supervised-landscape-v1", matrix_signature_s2),
                            )
                            st.session_state["t8_supervised_timings"]["heatmap_render"] = (
                                time.perf_counter() - heatmap_render_started_s2
                            )
                            timing_values_s2 = st.session_state["t8_supervised_timings"]
                            st.caption(
                                "Performance — cached preparation: statistics "
                                f"{timing_values_s2.get('statistics', 0.0):.2f} s · "
                                f"ordering: {timing_values_s2.get('ordering', 0.0):.2f} s · "
                                f"matrix subset: {timing_values_s2.get('matrix_subset', 0.0):.2f} s · "
                                "current heatmap render: "
                                f"{timing_values_s2.get('heatmap_render', 0.0):.2f} s. "
                                "Cached preparation stages are not rerun by co-localization changes."
                            )

                            figure_export_col_s2, class_export_col_s2, bed_export_col_s2 = st.columns(3)
                            render_plotly_figure_downloads(
                                fig_super_heat,
                                file_stem="PeakSig_Supervised_Landscape",
                                key_prefix="t8_supervised_landscape",
                                width=1400,
                                height=750,
                                container=figure_export_col_s2,
                            )
                            _render_lazy_csv_download(
                                ordered_super_df[[
                                    "locus", "Significance_Class", "diff_frac",
                                    "log2_or", "p_value", "fdr",
                                ]],
                                cache_token=display_signature_s2,
                                key_prefix="t8_supervised_classes",
                                file_name="PeakSig_Supervised_Loci_Classes.csv",
                                prepare_label="Prepare class assignments CSV",
                                download_label="📋 Download Class Assignments (.CSV)",
                                container=class_export_col_s2,
                            )
                            _render_lazy_group_bed_download(
                                ordered_super_df[["locus", "Significance_Class"]],
                                locus_column="locus",
                                group_column="Significance_Class",
                                cache_token=display_signature_s2,
                                key_prefix="t8_supervised_group_beds",
                                file_name="PeakSig_Supervised_Locus_Groups.zip",
                                expected_groups=(
                                    "Significant in Target",
                                    "Significant in Background",
                                    "Not Significant",
                                ),
                                container=bed_export_col_s2,
                            )

                            # VIEW 2: ACCESSIBILITY SIGNAL BOXPLOT
                            st.divider()
                            st.markdown("#### 2. Accessibility Signal Distribution by Category")
                            st.caption(
                                f"Horizontal boxplot profiling open track percentage distribution across **{chosen_meta_col_s2}** annotations stratified by statistical category."
                            )

                            col_b1, col_b2 = st.columns([1.5, 1.5])
                            with col_b1:
                                selected_sec2_class = col_b1.selectbox(
                                    "Evaluate Loci Across Statistical Class:",
                                    options=["All Loci (Combined)", "Significant in Target", "Significant in Background",
                                             "Not Significant"],
                                    index=1,
                                    key="t8_sec2_boxplot_class_picker",
                                    help="Statistical locus class summarized in the accessibility distribution plot."
                                )
                            with col_b2:
                                show_pts_sec2_box = col_b2.checkbox(
                                    "Show Individual Loci / Outliers",
                                    value=True,
                                    key="t8_sec2_boxplot_pts",
                                    help="Overlay individual locus values on the distribution boxplots."
                                )

                            distribution_signature_s2 = display_signature_s2 + (str(selected_sec2_class),)
                            distribution_cache_s2 = st.session_state.get("t8_supervised_distribution_cache")
                            if (
                                distribution_cache_s2 is None
                                or distribution_cache_s2.get("signature") != distribution_signature_s2
                            ):
                                distribution_started_s2 = time.perf_counter()
                                if selected_sec2_class == "All Loci (Combined)":
                                    active_sec2_loci = ordered_super_df["locus"]
                                else:
                                    active_sec2_loci = ordered_super_df[
                                        ordered_super_df["Significance_Class"] == selected_sec2_class
                                    ]["locus"]
                                valid_active_loci = mat_filt_s2.index.intersection(active_sec2_loci)
                                sub_sec2_mat = mat_filt_s2.loc[valid_active_loci]
                                col_annots_list_s2 = []
                                for c in sub_sec2_mat.columns:
                                    c_clean = pd.Series([c]).astype(str).str.strip().str.replace(
                                        clean_pat, "", regex=True
                                    ).iloc[0]
                                    col_annots_list_s2.append(
                                        clean_lookup_s2.get(c_clean, exact_lookup_s2.get(c, "Unannotated"))
                                    )
                                col_annots_s2 = _normalize_grouping_annotations(
                                    col_annots_list_s2,
                                    sub_sec2_mat.columns,
                                )
                                valid_annots_s2 = sorted(
                                    [a for a in col_annots_s2.unique().tolist() if a != "Unannotated"],
                                    key=str.casefold,
                                )
                                dist_records_sec2 = []
                                for ann in valid_annots_s2:
                                    tracks_in_ann = col_annots_s2[col_annots_s2 == ann].index
                                    if len(tracks_in_ann) > 0:
                                        pct_open_vals = (
                                            sub_sec2_mat[tracks_in_ann].mean(axis=1) * 100.0
                                        ).values
                                        dist_records_sec2.extend(
                                            {"Annotation": ann, "pct_open": val}
                                            for val in pct_open_vals
                                        )
                                distribution_cache_s2 = {
                                    "signature": distribution_signature_s2,
                                    "data": pd.DataFrame(dist_records_sec2),
                                    "locus_count": len(sub_sec2_mat),
                                    "seconds": time.perf_counter() - distribution_started_s2,
                                }
                                st.session_state["t8_supervised_distribution_cache"] = distribution_cache_s2
                            df_sec2_dist_plot = distribution_cache_s2["data"].copy()
                            sub_sec2_locus_count = distribution_cache_s2["locus_count"]
                            st.caption(
                                "Distribution preparation (cached until the class or supervised "
                                f"configuration changes): {distribution_cache_s2['seconds']:.2f} s"
                            )

                            if df_sec2_dist_plot.empty:
                                st.info(f"No active tracks found for loci in '{selected_sec2_class}'.")
                            else:
                                annot_order_s2 = (
                                    df_sec2_dist_plot.groupby("Annotation")["pct_open"]
                                    .median()
                                    .sort_values(ascending=False)
                                    .index.tolist()[:5]
                                )
                                df_sec2_dist_plot = df_sec2_dist_plot[
                                    df_sec2_dist_plot["Annotation"].isin(annot_order_s2)
                                ].copy()
                                df_sec2_dist_plot["Annotation"] = pd.Categorical(df_sec2_dist_plot["Annotation"],
                                                                                 categories=annot_order_s2, ordered=True)
                                df_sec2_dist_plot = df_sec2_dist_plot.sort_values("Annotation")

                                box_h_s2 = categorical_plot_height(
                                    len(annot_order_s2), minimum=360, maximum=500
                                )
                                pts_style_s2 = 'all' if show_pts_sec2_box and len(df_sec2_dist_plot) <= 3500 else (
                                    'outliers' if show_pts_sec2_box else False)

                                qual_palette_s2 = px.colors.qualitative.Plotly + px.colors.qualitative.Dark24
                                annot_colors_s2 = {
                                    a: qual_palette_s2[idx % len(qual_palette_s2)]
                                    for idx, a in enumerate(annot_order_s2)
                                }

                                fig_sec2_box = px.box(
                                    df_sec2_dist_plot,
                                    x="pct_open",
                                    y="Annotation",
                                    color="Annotation",
                                    color_discrete_map=annot_colors_s2,
                                    category_orders={"Annotation": annot_order_s2},
                                    points=pts_style_s2,
                                    orientation="h",
                                    template="plotly_white",
                                    height=box_h_s2,
                                    labels={
                                        "pct_open": f"Accessibility Rate (%) [{selected_sec2_class}]",
                                        "Annotation": chosen_meta_col_s2
                                    }
                                )
                                fig_sec2_box.update_traces(
                                    jitter=0.25,
                                    pointpos=0,
                                    marker=dict(size=4.5, opacity=0.75, line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                )
                                fig_sec2_box.update_layout(
                                    title=dict(
                                        text=(
                                            f"<b>{chosen_meta_col_s2} Overlap Distribution ({selected_sec2_class})</b><br>"
                                            f"<sup><b>Target Factor:</b> {selected_factor_s2} | Evaluated across {sub_sec2_locus_count:,} Loci</sup>"
                                        ),
                                        font=dict(size=14, color="#111111")
                                    ),
                                    showlegend=False,
                                    boxgap=0.35,
                                    xaxis=dict(
                                        side='top',
                                        showgrid=True,
                                        gridcolor="rgba(200, 200, 200, 0.4)",
                                        range=[0, 100],
                                        title="Overlap %"
                                    ),
                                    yaxis=dict(
                                        categoryorder='array',
                                        categoryarray=list(reversed(annot_order_s2)),
                                        showgrid=False,
                                        title=chosen_meta_col_s2,
                                        tickfont=dict(size=11)
                                    ),
                                    margin=dict(l=220, t=90, b=30, r=40)
                                )
                                fig_sec2_box = _style_context_distribution_figure(fig_sec2_box)

                                render_responsive_plotly_chart(
                                    fig_sec2_box, key="t8_sec2_signal_box_fig"
                                )

                                sec2_distribution_stem = (
                                    f"PeakSig_{selected_sec2_class.replace(' ', '_')}_{chosen_meta_col_s2}_Dist"
                                )
                                distribution_figure_col_s2, distribution_csv_col_s2 = st.columns(2)
                                render_plotly_figure_downloads(
                                    fig_sec2_box,
                                    file_stem=sec2_distribution_stem,
                                    key_prefix="t8_sec2_distribution",
                                    width=1200,
                                    height=box_h_s2 + 60,
                                    container=distribution_figure_col_s2,
                                )
                                _render_lazy_csv_download(
                                    df_sec2_dist_plot,
                                    cache_token=distribution_signature_s2,
                                    key_prefix="t8_supervised_distribution",
                                    file_name=(
                                        f"PeakSig_{selected_sec2_class.replace(' ', '_')}_"
                                        f"{chosen_meta_col_s2}_Dist.csv"
                                    ),
                                    prepare_label="Prepare complete boxplot data CSV",
                                    download_label="📋 Download Boxplot Data (.CSV)",
                                    container=distribution_csv_col_s2,
                                )

                            # VIEW 3: FULL RESULTS TABLE & EXPORT
                            st.divider()
                            with st.expander("📋 Statistical Records: Two-Group Contingency Table", expanded=False):
                                statistical_records = res_df[[
                                    'locus', 'Significance_Class', 'hits_g1', 'total_g1',
                                    'frac_g1', 'hits_g2', 'total_g2', 'frac_g2',
                                    'diff_frac', 'odds_ratio', 'log2_or', 'p_value', 'fdr',
                                ]]
                                statistical_preview = statistical_records.head(1000)
                                if len(statistical_records) > len(statistical_preview):
                                    st.caption(
                                        f"Showing the first {len(statistical_preview):,} of "
                                        f"{len(statistical_records):,} records. The download contains all rows."
                                    )
                                st.dataframe(
                                    statistical_preview.style.format({
                                        "frac_g1": "{:.1%}",
                                        "frac_g2": "{:.1%}",
                                        "diff_frac": "{:.1%}",
                                        "odds_ratio": "{:.2f}",
                                        "log2_or": "{:.2f}",
                                        "p_value": "{:.2e}",
                                        "fdr": "{:.2e}"
                                    }),
                                    width="stretch"
                                )

                                _render_lazy_csv_download(
                                    res_df,
                                    cache_token=display_signature_s2,
                                    key_prefix="t8_supervised_statistics",
                                    file_name="PeakSig_Context_TwoGroup_Specificity.csv",
                                    prepare_label="Prepare complete specificity statistics CSV",
                                    download_label="📥 Download Two-Group Specificity Statistics (.CSV)",
                                )

                            # VIEW 4: DYNAMIC MULTI-LEVEL ENRICHMENT PROFILE (3 STATISTICAL GROUPS)
                            st.divider()
                            st.subheader("Statistical-group enrichment")
                            st.caption(
                                "Evaluates epigenetic drivers and regulatory features across the 3 statistical categories "
                                "(Significant in Target, Significant in Background, Not Significant) using 1-vs-All differential background testing."
                            )

                            sel_db_sec2 = render_database_selector(
                                "Enrichment reference database",
                                key="t8_sec2_enrich_db_choice",
                                database_config=db_config,
                                default_database="Cistrome Tranfac",
                            )
                            col_pe2, col_pe3 = st.columns(2)
                            with col_pe2:
                                sec2_min_overlap = col_pe2.number_input(
                                    "Filter: Min Overlap Loci:",
                                    value=1,
                                    min_value=1,
                                    key="t8_sec2_min_overlap",
                                    help="Require at least this many loci in a statistical class to overlap a reference track."
                                )
                            with col_pe3:
                                is_single_track_sec2 = is_single_observation_reference(sel_db_sec2)
                                default_min_tracks_sec2 = 1 if is_single_track_sec2 else 3
                                min_samp_sec2 = st.number_input(
                                    "Min Samples per Factor/Label:",
                                    value=default_min_tracks_sec2,
                                    min_value=1,
                                    key="t8_sec2_min_samp_choice",
                                    help="Hide factors or labels represented by fewer reference tracks than this threshold."
                                )

                            run_group_enrichment_t8 = st.button(
                                "🚀 Run 3-Group Marker Discovery",
                                type="primary",
                                key="t8_btn_run_sec2_enrich",
                            ) or st.session_state.pop(
                                "t8_example_pending_group_enrich", False
                            )
                            if run_group_enrichment_t8:
                                try:
                                    pbar_s2 = st.progress(0, text="Initializing PeakSig Engine & Global Background...")
                                    db_p_s2 = db_config[sel_db_sec2]["path"]
                                    m_df_s2 = get_cached_metadata_for_db(sel_db_sec2, db_config[sel_db_sec2]["map"])

                                    q_total_global_s2 = len(ordered_super_df)
                                    bed_strings_global_s2 = ordered_super_df['locus'].str.replace(':', '\t', regex=False).str.replace(
                                        '-', '\t', regex=False) + '\n'
                                    bed_bytes_global_s2 = ''.join(bed_strings_global_s2).encode('utf-8')

                                    res_global_s2 = run_peaksig(db_p_s2, bed_bytes_global_s2, pbar=None)
                                    res_global_s2.set_index('track_id', inplace=True)
                                    global_overlaps_s2 = res_global_s2['exact_overlap_query_peaks'].rename('global_overlap')

                                    s2_results = []
                                    sec2_categories = ["Significant in Target", "Significant in Background", "Not Significant"]

                                    for idx_c, cat_name in enumerate(sec2_categories):
                                        pbar_s2.progress(
                                            int(((idx_c + 0.5) / 3) * 100),
                                            text=f"Scoring {cat_name} ({idx_c + 1}/3)..."
                                        )

                                        sub_cat_df = ordered_super_df[ordered_super_df["Significance_Class"] == cat_name]
                                        q_total_cat = len(sub_cat_df)

                                        if q_total_cat == 0:
                                            continue

                                        bed_strings_cat = sub_cat_df['locus'].str.replace(':', '\t', regex=False).str.replace('-', '\t',
                                                                                                                              regex=False) + '\n'
                                        bed_bytes_cat = ''.join(bed_strings_cat).encode('utf-8')

                                        res_cat = run_peaksig(db_p_s2, bed_bytes_cat, pbar=None)
                                        res_cat.set_index('track_id', inplace=True)

                                        df_math_s2 = res_cat[['track_name', 'exact_overlap_query_peaks', 'giggle_score']].join(
                                            global_overlaps_s2, how='inner')
                                        df_math_s2 = df_math_s2[df_math_s2['exact_overlap_query_peaks'] >= sec2_min_overlap].copy()

                                        if df_math_s2.empty:
                                            continue

                                        obs_fg = df_math_s2['exact_overlap_query_peaks'].fillna(0).to_numpy().astype(float)
                                        unshared_fg = np.maximum(0, q_total_cat - obs_fg)
                                        obs_bg = np.maximum(0, df_math_s2['global_overlap'].fillna(0).to_numpy().astype(float) - obs_fg)
                                        unshared_bg = np.maximum(0, (q_total_global_s2 - q_total_cat) - obs_bg)

                                        OR = (obs_fg * unshared_bg) / ((unshared_fg * obs_bg) + 1e-5)
                                        df_math_s2['OR'] = OR
                                        df_math_s2['Log2OR'] = np.log2(df_math_s2['OR'].replace(0, 0.001))

                                        n_total = obs_fg + unshared_fg + obs_bg + unshared_bg
                                        exp_1 = ((obs_fg + unshared_fg) * (obs_fg + obs_bg)) / n_total
                                        exp_2 = ((obs_fg + unshared_fg) * (unshared_fg + unshared_bg)) / n_total
                                        exp_3 = ((obs_bg + unshared_bg) * (obs_fg + obs_bg)) / n_total
                                        exp_4 = ((obs_bg + unshared_bg) * (unshared_fg + unshared_bg)) / n_total

                                        chi2_stat = (
                                                (np.abs(obs_fg - exp_1) - 0.5) ** 2 / exp_1 +
                                                (np.abs(unshared_fg - exp_2) - 0.5) ** 2 / exp_2 +
                                                (np.abs(obs_bg - exp_3) - 0.5) ** 2 / exp_3 +
                                                (np.abs(unshared_bg - exp_4) - 0.5) ** 2 / exp_4
                                        )
                                        df_math_s2['Pval'] = chi2.sf(chi2_stat, df=1)
                                        df_math_s2 = add_fdr_qvalues(df_math_s2, pval_col='Pval')
                                        df_math_s2['MinusLog10Pval'] = -np.log10(df_math_s2['Pval'].replace(0, 1e-300))

                                        # Do not join combined Cistrome metadata through local
                                        # BEDXP2 track IDs; merge_track_metadata resolves the
                                        # canonical GEO accession from the database filename.
                                        df_math_s2 = merge_track_metadata(df_math_s2.reset_index(), m_df_s2)

                                        if 'track_name_x' in df_math_s2.columns:
                                            df_math_s2 = df_math_s2.rename(columns={'track_name_x': 'track_name'})
                                            df_math_s2 = df_math_s2.drop(columns=['track_name_y'], errors='ignore')
                                        elif 'track_name' not in df_math_s2.columns:
                                            df_math_s2['track_name'] = df_math_s2['track_id'].astype(str)

                                        df_math_s2['Category'] = cat_name
                                        df_math_s2['Observed Hits'] = df_math_s2['exact_overlap_query_peaks']
                                        df_math_s2['Overlap_Ratio'] = df_math_s2['exact_overlap_query_peaks'] / q_total_cat

                                        s2_results.append(df_math_s2)

                                    pbar_s2.progress(100, text="Discovery Complete!")
                                    time.sleep(0.3)
                                    pbar_s2.empty()

                                    if s2_results:
                                        final_sec2_res = pd.concat(s2_results, ignore_index=True)
                                        final_sec2_res = build_enrichment_output(
                                            final_sec2_res,
                                            metadata=m_df_s2,
                                            reference_database=sel_db_sec2,
                                        )
                                        st.session_state['t8_sec2_enrich_res'] = final_sec2_res
                                        st.session_state['t8_sec2_active_db'] = sel_db_sec2
                                        st.success("✅ Multi-level enrichment finished across statistical groups!")
                                    else:
                                        st.warning("⚠️ No database tracks met the minimum overlap cutoff.")

                                except Exception as e:
                                    st.error(f"🚨 Enrichment Error: {e}")

                            # RENDERING ENRICHMENT SUBTABS PER STATISTICAL GROUP
                            if st.session_state.get('t8_sec2_enrich_res') is not None:
                                sec2_res_all = st.session_state['t8_sec2_enrich_res']
                                _, all_group_tables_col = st.columns([3, 1])
                                combined_groups = sec2_res_all.copy()
                                if 'Category' in combined_groups.columns:
                                    combined_groups.insert(0, "Input_or_Group", combined_groups['Category'])
                                combined_groups = build_enrichment_output(
                                    combined_groups,
                                    reference_database=st.session_state.get('t8_sec2_active_db'),
                                )
                                all_group_tables_col.download_button(
                                    "📥 Download all grouping tables",
                                    combined_groups.to_csv(index=False).encode("utf-8"),
                                    "PeakSig_All_Context_Grouping_Tables.csv",
                                    "text/csv",
                                    key="t8_download_all_grouping_tables",
                                    width="stretch",
                                )
                                active_sec2_db_key = st.session_state.get('t8_sec2_active_db', '')
                                active_sec2_db = active_sec2_db_key.upper()
                                active_sec2_db_id = database_id(active_sec2_db_key) or ""
                                active_sec2_defaults = database_defaults(active_sec2_db_key)

                                is_histone_s2 = active_sec2_db_id == "encode_histone"
                                is_tf_s2 = active_sec2_db_id == "encode_tfs"
                                is_atac_s2 = active_sec2_db_id == "encode_atac_encode_only"
                                is_encode_s2 = is_histone_s2 or is_tf_s2 or is_atac_s2
                                is_cistrome_accessibility_s2 = (
                                    active_sec2_db_id == "cistrome_chromatin_accessibility"
                                )
                                is_tcga_atac_s2 = active_sec2_db_id == "tcga_atac"
                                has_factor_metadata_s2 = (
                                    'Factor' in sec2_res_all.columns and sec2_res_all['Factor'].notna().any()
                                )

                                st.subheader("Refine factor and sample annotations")
                                if has_factor_metadata_s2:
                                    col_sg1, col_sg2, col_sg3, col_sg4 = st.columns([1.5, 1.5, 1.2, 1.1], gap="small")
                                else:
                                    col_sg1, col_sg4 = st.columns(2, gap="small")

                                if has_factor_metadata_s2:
                                    grouping_candidates_s2 = [c for c in candidate_meta_cols if c in sec2_res_all.columns]
                                    for grouping_column in available_grouping_columns(sec2_res_all):
                                        if grouping_column not in grouping_candidates_s2:
                                            grouping_candidates_s2.append(grouping_column)
                                    grouping_options_s2 = ["None (General Enrichment)"] + (
                                        grouping_candidates_s2 if grouping_candidates_s2 else ["track_name"])

                                    all_factors_s2 = set()
                                    if 'Factor' in sec2_res_all.columns:
                                        all_factors_s2 = set(sec2_res_all['Factor'].dropna().astype(str).unique())
                                        all_factors_s2.discard("Unannotated")
                                        all_factors_s2.discard("nan")

                                    factor_options_s2 = ["ALL Factors"] + sorted(list(all_factors_s2))
                                    total_f_count_s2 = len(all_factors_s2) if all_factors_s2 else 1
                                    default_top_s2 = total_f_count_s2 if total_f_count_s2 <= 40 or is_histone_s2 else min(25,
                                                                                                                          total_f_count_s2)

                                    if not is_atac_s2:
                                        global_factor_s2 = col_sg1.selectbox(
                                            "Target Factor",
                                            options=factor_options_s2,
                                            index=(
                                                factor_options_s2.index(active_sec2_defaults.get("target_factor"))
                                                if active_sec2_defaults.get("target_factor") in factor_options_s2
                                                else 0
                                            ),
                                            key=f"t8_sec2_global_factor_ctrl::{active_sec2_db}::cistrome_defaults_v1",
                                            help="Restrict the enrichment plot to one factor, or retain all factors."
                                        )
                                    elif is_atac_s2:
                                        col_sg1.text_input("Active Modality", value="ATAC (All Tracks)", disabled=True,
                                                           key="t8_sec2_global_atac_ctrl",
                                                           help="ATAC collections contain one active accessibility modality across all tracks.")
                                        global_factor_s2 = "ATAC"
                                    else:
                                        global_factor_s2 = "ALL Factors"

                                    broad_organ_option_s2 = next(
                                        (option for option in grouping_options_s2 if str(option).lower() == "broad_organ"),
                                        None,
                                    )
                                    organ_option_s2 = next(
                                        (option for option in grouping_options_s2 if str(option).lower() == "organ"),
                                        None,
                                    )
                                    configured_group_s2 = active_sec2_defaults.get("grouping_annotation")
                                    if configured_group_s2 in grouping_options_s2:
                                        default_group_index_s2 = grouping_options_s2.index(configured_group_s2)
                                    elif (
                                        is_encode_s2
                                        and global_factor_s2 != "ALL Factors"
                                        and broad_organ_option_s2 is not None
                                    ):
                                        default_group_index_s2 = grouping_options_s2.index(broad_organ_option_s2)
                                    else:
                                        default_group_index_s2 = 0
                                    global_group_s2 = col_sg2.selectbox(
                                        "Grouping Annotation",
                                        options=grouping_options_s2,
                                        index=default_group_index_s2,
                                        key=f"t8_sec2_global_group_ctrl::{active_sec2_db}::{global_factor_s2}",
                                        help="Annotation used to combine reference tracks into plot rows."
                                    )

                                    global_topn_s2 = col_sg3.number_input(
                                        "Top Factors/Groups",
                                        min_value=1,
                                        max_value=max(1, total_f_count_s2),
                                        value=max(1, default_top_s2),
                                        step=1,
                                        key="t8_sec2_global_topn_ctrl",
                                        help="Maximum number of top-ranked factors or annotation groups to display."
                                    )

                                else:
                                    col_map_s2_t1 = {c.lower(): c for c in sec2_res_all.columns}
                                    chosen_l_s2 = 'track_name'
                                    for cand in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                                        if cand in col_map_s2_t1:
                                            chosen_l_s2 = col_map_s2_t1[cand]
                                            break

                                    all_cand_labels_s2 = set(sec2_res_all[chosen_l_s2].dropna().astype(str).unique())
                                    total_non_s2 = max(1, len(all_cand_labels_s2))
                                    default_top_s2 = total_non_s2 if total_non_s2 <= 40 else min(25, total_non_s2)

                                    global_topn_s2 = col_sg1.number_input(
                                        "Top Factors to Display",
                                        min_value=1,
                                        max_value=total_non_s2,
                                        value=default_top_s2,
                                        step=5,
                                        key="t8_sec2_nonencode_topn",
                                        help="Maximum number of top-ranked factors or labels to display."
                                    )
                                    global_factor_s2 = "ALL Factors"
                                    global_group_s2 = "None (General Enrichment)"

                                min_box_samples_s2 = render_minimum_boxplot_samples(
                                    key_prefix="t8_super_boxplot",
                                    container=col_sg4,
                                    database_name=active_sec2_db_key,
                                )
                                (selected_group_values_s2, sec2_plot_metric,
                                 sec2_metric_col, dot_metric_s2) = _render_context_annotation_refinement(
                                    sec2_res_all, factor=global_factor_s2, grouping=global_group_s2,
                                    filter_key=f"t8_super_group_filter::{active_sec2_db}", boxplot_key="t8_super_boxplot",
                                    metric_key="t8_sec2_metric_radio",
                                    dot_size_key="t8_sec2_dot_size_metric",
                                )
                                active_categories_s2 = [c for c in
                                                        ["Significant in Target", "Significant in Background", "Not Significant"] if
                                                        c in sec2_res_all['Category'].unique()]
                                sec2_group_tabs = st.tabs([f"📂 {cat_name}" for cat_name in active_categories_s2])

                                for tab_idx_sg, cat_name in enumerate(active_categories_s2):
                                    with sec2_group_tabs[tab_idx_sg]:
                                        df_grp = sec2_res_all[sec2_res_all['Category'] == cat_name].copy()

                                        st.success(
                                            f"🏷️ **Active Configuration:** Category: `{cat_name}` | "
                                            f"Database: `{active_sec2_db}` | Metric: `{sec2_plot_metric}` | "
                                            f"Grouping Field: `{global_group_s2}` | Target Factor: `{global_factor_s2}`"
                                        )

                                        if has_factor_metadata_s2:
                                            has_grouping_s2 = (global_group_s2 != "None (General Enrichment)")
                                            sel_grp_col_s2 = global_group_s2 if has_grouping_s2 else "Factor"

                                            if 'Factor' in df_grp.columns:
                                                df_grp['Factor'] = df_grp['Factor'].astype(str).replace(
                                                    r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna(
                                                    "Unannotated")
                                            if has_grouping_s2 and sel_grp_col_s2 in df_grp.columns:
                                                df_grp[sel_grp_col_s2] = df_grp[sel_grp_col_s2].astype(str).replace(
                                                    r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna(
                                                    "Unannotated")
                                            if (
                                                selected_group_values_s2
                                                and selected_group_values_s2["values"]
                                            ):
                                                filter_column_s2 = find_column(
                                                    df_grp, str(selected_group_values_s2["column"])
                                                )
                                            else:
                                                filter_column_s2 = None
                                            if filter_column_s2:
                                                df_grp = df_grp[
                                                    df_grp[filter_column_s2].astype("string").str.strip().isin(
                                                        selected_group_values_s2["values"]
                                                    )
                                                ].copy()

                                            target_eval_col_s2 = sel_grp_col_s2 if has_grouping_s2 else (
                                                'Factor' if 'Factor' in df_grp.columns else 'track_name')
                                            effective_min_s2 = min_samp_sec2
                                            is_dot_matrix_s2 = has_grouping_s2 and global_factor_s2 == "ALL Factors"
                                            if (
                                                not is_dot_matrix_s2
                                                and not is_single_observation_reference(active_sec2_db)
                                            ):
                                                effective_min_s2 = max(effective_min_s2, min_box_samples_s2)
                                            counts_s2 = df_grp.groupby(target_eval_col_s2)['track_id'].transform('count')
                                            df_grp = df_grp[counts_s2 >= effective_min_s2].copy()

                                            if df_grp.empty:
                                                st.warning(f"⚠️ No tracks passed the minimum samples filter ({effective_min_s2}).")
                                            else:
                                                if not has_grouping_s2:
                                                    plot_label_grp = 'Factor' if 'Factor' in df_grp.columns else 'track_name'
                                                    all_ranked_grp = (
                                                        df_grp.groupby(plot_label_grp)[sec2_metric_col]
                                                        .median()
                                                        .sort_values(ascending=False)
                                                        .index.tolist()
                                                    )
                                                    ord_display_grp = all_ranked_grp[:int(global_topn_s2)]
                                                    df_plot_grp = df_grp[df_grp[plot_label_grp].isin(ord_display_grp)].copy()

                                                    df_plot_grp[plot_label_grp] = pd.Categorical(df_plot_grp[plot_label_grp],
                                                                                                 categories=ord_display_grp, ordered=True)
                                                    df_plot_grp = df_plot_grp.sort_values(plot_label_grp)

                                                    chart_h_grp = categorical_plot_height(len(ord_display_grp), has_legend=True)
                                                    h_data_grp = [c for c in candidate_meta_cols + ['Observed Hits', 'Pval', 'FDR_qval'] if c in df_plot_grp.columns]

                                                    fig_grp = px.box(
                                                        df_plot_grp,
                                                        x=sec2_metric_col,
                                                        y=plot_label_grp,
                                                        color=plot_label_grp,
                                                        hover_data=h_data_grp,
                                                        template='simple_white',
                                                        height=chart_h_grp,
                                                        points=False,
                                                        color_discrete_sequence=px.colors.qualitative.Plotly
                                                    )
                                                    fig_grp.update_traces(
                                                        boxpoints=False,
                                                        pointpos=0,
                                                        jitter=0.25,
                                                        marker=dict(size=4.5, opacity=0.75,
                                                                    line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                                    )
                                                    fig_grp = add_bordered_boxplot_points(
                                                        fig_grp, df_plot_grp, x=sec2_metric_col, y=plot_label_grp,
                                                        category_order=list(ord_display_grp),
                                                        force_bar=is_single_observation_reference(active_sec2_db),
                                                        settings_key_prefix="t8_super_boxplot",
                                                    )
                                                    if sec2_metric_col == "Log2OR":
                                                        fig_grp.add_vline(x=0, line_dash="dash", line_color="red", line_width=1.5)

                                                    fig_grp.update_layout(
                                                        title=dict(
                                                            text=f"<b>{cat_name}: Enrichment Profile ({plot_label_grp.capitalize()})</b>",
                                                            font=dict(size=15, color="#111111")
                                                        ),
                                                        showlegend=True,
                                                        yaxis={
                                                            'categoryorder': 'array',
                                                            'categoryarray': list(reversed(ord_display_grp)),
                                                            'showgrid': False,
                                                            'showline': False
                                                        },
                                                        xaxis={'side': 'top', 'showgrid': True, 'gridcolor': "rgba(200, 200, 200, 0.4)",
                                                               'showline': False},
                                                        margin=dict(l=150, t=80, b=20, r=20)
                                                    )

                                                    render_responsive_plotly_chart(
                                                        fig_grp, key=f"t8_sec2_box_{tab_idx_sg}",
                                                        viewport_fraction=0.5,
                                                    )

                                                elif has_grouping_s2 and (global_factor_s2 == "ALL Factors"):
                                                    agg_s2_plot = (
                                                        df_grp.groupby(['Factor', sel_grp_col_s2])
                                                        .agg(
                                                            Median_Score=(sec2_metric_col, 'median'),
                                                            Max_Score=(sec2_metric_col, 'max'),
                                                            Track_Count=('track_id', 'count')
                                                        )
                                                        .reset_index()
                                                    )
                                                    ranked_f_s2 = (
                                                        df_grp.groupby('Factor')[sec2_metric_col]
                                                        .median()
                                                        .sort_values(ascending=False)
                                                        .index.tolist()
                                                    )
                                                    display_f_s2 = ranked_f_s2[:int(global_topn_s2)]
                                                    agg_plot_sub = agg_s2_plot[agg_s2_plot['Factor'].isin(display_f_s2)].copy()

                                                    if dot_metric_s2 == "Enrichment Score":
                                                        agg_plot_sub['Plot_Size'] = agg_plot_sub['Median_Score'].clip(lower=0.0) + 1.0
                                                    else:
                                                        agg_plot_sub['Plot_Size'] = agg_plot_sub['Track_Count'].astype(float)

                                                    chart_h_s2 = categorical_plot_height(len(display_f_s2), minimum=340)

                                                    fig_grp = px.scatter(
                                                        agg_plot_sub,
                                                        x=sel_grp_col_s2,
                                                        y='Factor',
                                                        color='Median_Score',
                                                        size='Plot_Size',
                                                        size_max=22,
                                                        color_continuous_scale='Reds',
                                                        hover_data={
                                                            'Median_Score': ':.2f',
                                                            'Track_Count': True,
                                                            'Max_Score': ':.2f',
                                                            'Plot_Size': False,
                                                            sel_grp_col_s2: True,
                                                            'Factor': True
                                                        },
                                                        template='simple_white',
                                                        height=chart_h_s2
                                                    )
                                                    fig_grp.update_layout(
                                                        title=dict(
                                                            text=f"<b>{cat_name}: Enrichment Matrix (Factors vs. {sel_grp_col_s2})</b>",
                                                            font=dict(size=15)),
                                                        xaxis=dict(side='top', tickangle=-45, showgrid=True,
                                                                   gridcolor="rgba(200, 200, 200, 0.2)",
                                                                   title=dict(text=sel_grp_col_s2, font=dict(size=13))),
                                                        yaxis={
                                                            'categoryorder': 'array',
                                                            'categoryarray': list(reversed(display_f_s2)),
                                                            'showgrid': True,
                                                            'gridcolor': "rgba(200, 200, 200, 0.2)",
                                                            'title': dict(text="Factor", font=dict(size=13))
                                                        },
                                                        coloraxis_colorbar=dict(title=f"Median {sec2_plot_metric}"),
                                                        margin=dict(l=150, t=110, b=30, r=30)
                                                    )

                                                    render_responsive_plotly_chart(
                                                        fig_grp, key=f"t8_sec2_matrix_{tab_idx_sg}"
                                                    )

                                                else:
                                                    df_sub_grp = df_grp[df_grp[
                                                                            'Factor'] == global_factor_s2].copy() if not is_atac_s2 else df_grp.copy()

                                                    if df_sub_grp.empty:
                                                        st.warning(f"No tracks found for {global_factor_s2} in {cat_name}.")
                                                    else:
                                                        ranked_grp_sub = (
                                                            df_sub_grp.groupby(sel_grp_col_s2)[sec2_metric_col]
                                                            .median()
                                                            .sort_values(ascending=False)
                                                            .index.tolist()
                                                        )
                                                        display_grp_sub = ranked_grp_sub[:int(global_topn_s2)]
                                                        df_sub_plot_grp = df_sub_grp[
                                                            df_sub_grp[sel_grp_col_s2].isin(display_grp_sub)].copy()

                                                        df_sub_plot_grp[sel_grp_col_s2] = pd.Categorical(
                                                            df_sub_plot_grp[sel_grp_col_s2], categories=display_grp_sub, ordered=True)
                                                        df_sub_plot_grp = df_sub_plot_grp.sort_values(sel_grp_col_s2)

                                                        chart_h_grp = categorical_plot_height(len(display_grp_sub), has_legend=True)
                                                        h_data_grp = [c for c in candidate_meta_cols + ['track_name', 'Observed Hits', 'Pval', 'FDR_qval'] if c in df_sub_plot_grp.columns]

                                                        fig_grp = px.box(
                                                            df_sub_plot_grp,
                                                            x=sec2_metric_col,
                                                            y=sel_grp_col_s2,
                                                            color=sel_grp_col_s2,
                                                            hover_data=h_data_grp,
                                                            template='simple_white',
                                                            height=chart_h_grp,
                                                            points=False,
                                                            color_discrete_sequence=px.colors.qualitative.Plotly
                                                        )
                                                        fig_grp.update_traces(
                                                            boxpoints=False,
                                                            pointpos=0,
                                                            jitter=0.25,
                                                            marker=dict(size=4.5, opacity=0.75,
                                                                        line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                                        )
                                                        fig_grp = add_bordered_boxplot_points(
                                                            fig_grp, df_sub_plot_grp, x=sec2_metric_col, y=sel_grp_col_s2,
                                                            category_order=list(display_grp_sub),
                                                            force_bar=is_single_observation_reference(active_sec2_db),
                                                            settings_key_prefix="t8_super_boxplot",
                                                        )
                                                        if sec2_metric_col == "Log2OR":
                                                            fig_grp.add_vline(x=0, line_dash="dash", line_color="red", line_width=1.5)

                                                        fig_grp.update_layout(
                                                            title=dict(
                                                                text=f"<b>{cat_name}: {global_factor_s2} across {sel_grp_col_s2}</b>",
                                                                font=dict(size=15)),
                                                            showlegend=True,
                                                            xaxis=dict(side='top', showgrid=True, gridcolor="rgba(200, 200, 200, 0.4)",
                                                                       title=fig_grp.layout.xaxis.title.text),
                                                            yaxis={
                                                                'categoryorder': 'array',
                                                                'categoryarray': list(reversed(display_grp_sub)),
                                                                'showgrid': False,
                                                                'title': sel_grp_col_s2
                                                            },
                                                            margin=dict(l=160, t=80, b=30, r=30)
                                                        )

                                                        render_responsive_plotly_chart(
                                                            fig_grp, key=f"t8_sec2_grp_box_{tab_idx_sg}",
                                                            viewport_fraction=0.5,
                                                        )

                                        else:
                                            col_map_grp = {c.lower(): c for c in df_grp.columns}
                                            plot_l_grp = 'track_name'
                                            for candidate in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                                                if candidate in col_map_grp and not (df_grp[col_map_grp[candidate]].astype(str).isin(
                                                        ["None", "Unknown", "nan", "NaN", ""])).all():
                                                    plot_l_grp = col_map_grp[candidate]
                                                    break

                                            df_grp[plot_l_grp] = df_grp[plot_l_grp].replace(
                                                r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna(
                                                "Unannotated / Other")
                                            effective_min_non_s2 = min_samp_sec2
                                            if not is_single_observation_reference(active_sec2_db):
                                                effective_min_non_s2 = max(effective_min_non_s2, min_box_samples_s2)
                                            counts_non_grp = df_grp.groupby(plot_l_grp)['track_id'].transform('count')
                                            df_filt_grp = df_grp[counts_non_grp >= effective_min_non_s2].copy()

                                            if df_filt_grp.empty:
                                                st.warning(f"⚠️ No tracks passed the filter (Min Samples={effective_min_non_s2}).")
                                            else:
                                                all_ranked_non_grp = df_filt_grp.groupby(plot_l_grp)[
                                                    sec2_metric_col].median().sort_values(ascending=False).index.tolist()
                                                ord_non_grp = all_ranked_non_grp[:int(global_topn_s2)]
                                                df_filt_plot_grp = df_filt_grp[df_filt_grp[plot_l_grp].isin(ord_non_grp)].copy()

                                                df_filt_plot_grp[plot_l_grp] = pd.Categorical(df_filt_plot_grp[plot_l_grp],
                                                                                              categories=ord_non_grp, ordered=True)
                                                df_filt_plot_grp = df_filt_plot_grp.sort_values(plot_l_grp)

                                                is_agg_grp = (
                                                    df_filt_plot_grp.groupby(plot_l_grp)['track_id'].count().max() > 1
                                                    and not is_single_observation_reference(active_sec2_db)
                                                )
                                                chart_h_grp = categorical_plot_height(len(ord_non_grp), has_legend=True)
                                                h_data_grp = [c for c in ['Observed Hits', 'Pval', 'FDR_qval'] if
                                                              c in df_filt_plot_grp.columns]

                                                if is_agg_grp:
                                                    fig_grp = px.box(
                                                        df_filt_plot_grp,
                                                        x=sec2_metric_col,
                                                        y=plot_l_grp,
                                                        color=plot_l_grp,
                                                        hover_data=h_data_grp,
                                                        template='simple_white',
                                                        height=chart_h_grp,
                                                        points=False,
                                                        color_discrete_sequence=px.colors.qualitative.Plotly
                                                    )
                                                    fig_grp.update_traces(
                                                        boxpoints=False,
                                                        pointpos=0,
                                                        jitter=0.25,
                                                        marker=dict(size=4.5, opacity=0.75,
                                                                    line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                                    )
                                                    fig_grp = add_bordered_boxplot_points(
                                                        fig_grp, df_filt_plot_grp, x=sec2_metric_col, y=plot_l_grp,
                                                        category_order=list(ord_non_grp),
                                                        force_bar=is_single_observation_reference(active_sec2_db),
                                                        settings_key_prefix="t8_super_boxplot",
                                                    )
                                                else:
                                                    fig_grp = px.bar(
                                                        df_filt_plot_grp,
                                                        x=sec2_metric_col,
                                                        y=plot_l_grp,
                                                        color=plot_l_grp,
                                                        hover_data=h_data_grp,
                                                        orientation='h',
                                                        template='simple_white',
                                                        height=chart_h_grp,
                                                        color_discrete_sequence=px.colors.qualitative.Plotly
                                                    )
                                                    for trace in fig_grp.data:
                                                        trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                                        trace.marker.line.width = 1

                                                fig_grp.update_layout(
                                                    showlegend=bool(is_agg_grp),
                                                    yaxis={
                                                        'categoryorder': 'array',
                                                        'categoryarray': list(reversed(ord_non_grp)),
                                                        'showgrid': False,
                                                        'showline': False
                                                    },
                                                    xaxis={'side': 'top', 'showgrid': True, 'gridcolor': "rgba(200, 200, 200, 0.4)",
                                                           'showline': False},
                                                    margin=dict(l=150, t=80, b=20, r=20)
                                                )

                                                render_responsive_plotly_chart(
                                                    fig_grp, key=f"t8_sec2_nonencode_{tab_idx_sg}",
                                                    viewport_fraction=0.5,
                                                )

                        # =============================================================
                        # 🔍 SECTION II POST-ENRICHMENT: FOCUSED FACTOR MINI-HEATMAP VALIDATION
                        # =============================================================
                        st.divider()
                        st.subheader("Factor Co-localization Validation")
                        st.caption(
                            "Plots the 3-tier specificity landscape alongside aggregated driver TFs and, when available, "
                            "a third motif-occurrence/score heatmap with locked locus-rank alignment."
                        )

                        # Retrieve cached enrichment results safely
                        sec2_res_all = st.session_state.get('t8_sec2_enrich_res')
                        active_sec2_db = st.session_state.get('t8_sec2_active_db')

                        if sec2_res_all is not None and not sec2_res_all.empty and active_sec2_db:
                            if 'Factor' in sec2_res_all.columns:
                                enrich_factors_s2 = sorted([
                                    str(f) for f in sec2_res_all['Factor'].dropna().unique()
                                    if str(f) not in ["nan", "None", "", "Unannotated"]
                                ])
                            else:
                                enrich_factors_s2 = sorted(sec2_res_all['track_name'].dropna().astype(str).unique())

                            with st.form("t8_s2_coloc_settings_form", clear_on_submit=False):
                                candidate_scope_s2 = render_factor_annotation_scope(
                                    sec2_res_all,
                                    key_prefix="t8_s2_factor_scope",
                                    enrichment_filter=selected_group_values_s2,
                                )
                                candidate_results_s2 = apply_factor_annotation_scope(
                                    sec2_res_all, candidate_scope_s2
                                )
                                if not candidate_results_s2.empty:
                                    factor_field_s2 = (
                                        "Factor" if "Factor" in candidate_results_s2.columns else "track_name"
                                    )
                                    enrich_factors_s2 = sorted(
                                        str(value)
                                        for value in candidate_results_s2[factor_field_s2].dropna().unique()
                                        if str(value) not in ["nan", "None", "", "Unannotated"]
                                    )

                                ranking_results_s2 = (
                                    candidate_results_s2 if not candidate_results_s2.empty else sec2_res_all
                                )
                                effective_focus_min_s2 = int(min_samp_sec2)
                                if not is_single_observation_reference(active_sec2_db):
                                    effective_focus_min_s2 = max(
                                        effective_focus_min_s2,
                                        int(min_box_samples_s2),
                                    )
                                top_candidates_s2 = _rank_focused_factors(
                                    ranking_results_s2,
                                    sec2_metric_col,
                                    category="Significant in Target",
                                    min_samples=effective_focus_min_s2,
                                )
                                if not top_candidates_s2:
                                    top_candidates_s2 = _rank_focused_factors(
                                        ranking_results_s2,
                                        sec2_metric_col,
                                        category=None,
                                        min_samples=effective_focus_min_s2,
                                    )
                                default_focus_s2 = [f for f in top_candidates_s2[:3] if f in enrich_factors_s2]

                                focus_default_signature_s2 = (
                                    str(active_sec2_db),
                                    str(sec2_metric_col),
                                    tuple(default_focus_s2),
                                )
                                if st.session_state.get("t8_s2_focus_default_signature") != focus_default_signature_s2:
                                    st.session_state["t8_s2_focus_factors_select"] = default_focus_s2
                                    st.session_state["t8_s2_focus_default_signature"] = focus_default_signature_s2

                                col_s2_f1, col_s2_f2 = st.columns([2.5, 1.5])
                                with col_s2_f1:
                                    if candidate_scope_s2["mode"] == GROUP_ONE_FACTOR:
                                        preferred_single_s2 = default_focus_s2[0] if default_focus_s2 else (
                                            enrich_factors_s2[0] if enrich_factors_s2 else None
                                        )
                                        if (
                                            st.session_state.get("t8_s2_focus_single_factor")
                                            not in enrich_factors_s2
                                        ):
                                            st.session_state["t8_s2_focus_single_factor"] = preferred_single_s2
                                        selected_single_s2 = st.selectbox(
                                            f"Select one factor from {active_sec2_db}:",
                                            options=enrich_factors_s2,
                                            key="t8_s2_focus_single_factor",
                                            help="Select one factor for annotation-grouped track or percentage display.",
                                        )
                                        candidate_factors_s2 = [selected_single_s2] if selected_single_s2 else []
                                    else:
                                        candidate_factors_s2 = st.multiselect(
                                            f"Select Transcription Factor(s) from {active_sec2_db}:",
                                            options=enrich_factors_s2,
                                            key="t8_s2_focus_factors_select",
                                            select_all=False,
                                            max_selections=10,
                                            help="Select up to ten enriched factors for the aligned co-localization heatmap.",
                                        )

                                with col_s2_f2:
                                    if candidate_scope_s2["grouped"]:
                                        candidate_display_mode_s2 = (
                                            "Track Overlap Rate (%)"
                                            if candidate_scope_s2["display"] == ANNOTATION_OVERLAP
                                            else "Binary (≥1 Overlap)"
                                        )
                                        st.caption("The grouped-annotation display mode is selected above.")
                                    else:
                                        candidate_display_mode_s2 = st.radio(
                                            "Aggregated TF Plot Mode:",
                                            options=["Track Overlap Rate (%)", "Binary (≥1 Overlap)"],
                                            index=0,
                                            help="Show the percentage of factor tracks overlapping each locus or reduce it to binary presence.",
                                            key="t8_s2_focus_mode_radio"
                                        )

                                apply_coloc_settings_s2 = st.form_submit_button(
                                    "Update co-localization",
                                    type="primary",
                                    help="Apply these settings and rebuild only the co-localization outputs below.",
                                )

                            applied_coloc_s2 = st.session_state.get("t8_s2_coloc_applied_config")
                            if (
                                not isinstance(applied_coloc_s2, dict)
                                or applied_coloc_s2.get("database") != str(active_sec2_db)
                                or apply_coloc_settings_s2
                            ):
                                applied_coloc_s2 = {
                                    "database": str(active_sec2_db),
                                    "scope": candidate_scope_s2,
                                    "factors": list(candidate_factors_s2),
                                    "display_mode": str(candidate_display_mode_s2),
                                }
                                st.session_state["t8_s2_coloc_applied_config"] = applied_coloc_s2

                            focus_scope_s2 = applied_coloc_s2["scope"]
                            chosen_focus_factors_s2 = [
                                factor for factor in applied_coloc_s2.get("factors", [])
                                if factor in enrich_factors_s2
                            ]
                            focus_display_mode_s2 = applied_coloc_s2["display_mode"]
                            st.caption(
                                "Applied co-localization settings: "
                                f"{len(chosen_focus_factors_s2)} factor(s). Change the controls and click "
                                "**Update co-localization** to rebuild this section."
                            )

                            if chosen_focus_factors_s2:
                                # Reuse the exact display-filtered row subset and order from
                                # the supervised landscape above so the two heatmaps remain
                                # directly comparable.
                                ordered_super_loci_tuple = tuple(ordered_super_loci_plot)
                                focused_super_classes_s2 = list(ordered_super_classes_plot)
                                motif_mat_s2, motif_mode_s2 = render_focused_motif_overlay(
                                    list(ordered_super_loci_tuple), key_prefix="t8_s2_motif"
                                )

                                coloc_query_started_s2 = time.perf_counter()
                                with st.spinner(
                                        f"Querying {len(chosen_focus_factors_s2)} TF overlaps from {active_sec2_db}..."):
                                    sub_mat_s2, col_facs_s2 = get_external_factor_matrix(
                                        db_key=active_sec2_db,
                                        ordered_loci=ordered_super_loci_tuple,
                                        selected_factors=tuple(chosen_focus_factors_s2),
                                        annotation_column=str(focus_scope_s2["annotation_column"] or ""),
                                        annotation_values=tuple(focus_scope_s2["categories"]),
                                        grouped_annotation=(
                                            str(focus_scope_s2["annotation_column"] or "")
                                            if focus_scope_s2["grouped"]
                                            else ""
                                        ),
                                        grouped_display=str(focus_scope_s2["display"] or ""),
                                    )
                                coloc_query_seconds_s2 = time.perf_counter() - coloc_query_started_s2

                                displayed_focus_s2 = (
                                    list(sub_mat_s2.columns)
                                    if focus_scope_s2["grouped"] and len(sub_mat_s2.columns)
                                    else chosen_focus_factors_s2
                                )
                                focus_values_are_percent_s2 = bool(
                                    sub_mat_s2.attrs.get("preaggregated_percent", False)
                                )
                                focus_column_groups_s2 = list(
                                    sub_mat_s2.attrs.get("column_groups", [])
                                ) or None

                                # Reconstruct statistical class scaffolding self-sufficiently
                                class_order_s2 = ["Significant in Target", "Significant in Background",
                                                  "Not Significant"]
                                class_colors_s2 = {
                                    "Significant in Target": SUPERVISED_TARGET_COLOR,
                                    "Significant in Background": SUPERVISED_BACKGROUND_COLOR,
                                    "Not Significant": SUPERVISED_NOT_SIGNIFICANT_COLOR,
                                }
                                class_to_idx_s2 = {c: i for i, c in enumerate(class_order_s2)}

                                row_class_arr_s2 = np.array([
                                    class_to_idx_s2.get(c, 2) for c in focused_super_classes_s2
                                ])
                                class_color_map_s2 = []
                                for i, c_name in enumerate(class_order_s2):
                                    c_hex = class_colors_s2[c_name]
                                    class_color_map_s2.extend([[i / 3.0, c_hex], [(i + 1) / 3.0, c_hex]])

                                sec2_centers = []
                                for c_name in class_order_s2:
                                    idx_c = np.where(np.array(focused_super_classes_s2) == c_name)[0]
                                    if len(idx_c) > 0:
                                        short_lbl = "Target" if "Target" in c_name else (
                                            "BG" if "Background" in c_name else "NS")
                                        sec2_centers.append({
                                            'center': float(np.mean(idx_c)),
                                            'text': short_lbl
                                        })

                                # Extension-agnostic mapping for main matrix columns
                                meta_clean_facet_s2 = meta_df.drop_duplicates(subset=["track_name"]).copy()
                                meta_clean_facet_s2["clean_track"] = meta_clean_facet_s2["track_name"].astype(
                                    str).str.strip().str.replace(clean_pat, "", regex=True)
                                clean_facet_map_s2 = meta_clean_facet_s2.set_index("clean_track")[
                                    chosen_meta_col_s2].to_dict()
                                exact_facet_map_s2 = \
                                meta_df.drop_duplicates(subset=["track_name"]).set_index("track_name")[
                                    chosen_meta_col_s2].to_dict()

                                main_groups_list_s2 = []
                                for c in ordered_bin_s2_plot.columns:
                                    c_clean = \
                                    pd.Series([c]).astype(str).str.strip().str.replace(clean_pat, "", regex=True).iloc[
                                        0]
                                    main_groups_list_s2.append(
                                        clean_facet_map_s2.get(c_clean, exact_facet_map_s2.get(c, "Unannotated")))

                                fig_faceted_s2 = generate_combined_landscape_with_mini_hm(
                                    main_mat_df=ordered_bin_s2_plot,
                                    main_col_groups=main_groups_list_s2,
                                    main_group_col_name=chosen_meta_col_s2,
                                    tf_sub_mat=sub_mat_s2,
                                    tf_col_factors=col_facs_s2,
                                    ordered_loci=list(ordered_super_loci_tuple),
                                    selected_factors=displayed_focus_s2,
                                    heatmap_mode=focus_display_mode_s2,
                                    row_clusters_or_classes=row_class_arr_s2.tolist(),
                                    row_color_map=class_color_map_s2,
                                    cluster_centers=sec2_centers,
                                    title_suffix=f"Supervised Specificity vs. {active_sec2_db}",
                                    motif_mat_df=motif_mat_s2,
                                    motif_display_mode=motif_mode_s2,
                                    tf_values_are_percent=focus_values_are_percent_s2,
                                    tf_column_groups=focus_column_groups_s2,
                                    column_label_font_size=CONTEXT_HEATMAP_COLUMN_FONT_SIZE,
                                    omit_static_hover=True,
                                )

                                motif_signature_s2 = (
                                    str(motif_mode_s2),
                                    None if motif_mat_s2 is None else (
                                        tuple(motif_mat_s2.shape),
                                        tuple(str(column) for column in motif_mat_s2.columns),
                                        float(np.nansum(np.asarray(motif_mat_s2, dtype=float))),
                                    ),
                                )
                                coloc_signature_s2 = (
                                    matrix_signature_s2,
                                    str(active_sec2_db),
                                    scope_signature(focus_scope_s2),
                                    tuple(chosen_focus_factors_s2),
                                    str(focus_display_mode_s2),
                                    motif_signature_s2,
                                )
                                coloc_render_started_s2 = time.perf_counter()
                                render_adaptive_heatmap(
                                    fig_faceted_s2,
                                    key="t8_faceted_s2_plot",
                                    prefer_tilesig=True,
                                    cache_token=("supervised-colocalization-v1", coloc_signature_s2),
                                )
                                coloc_render_seconds_s2 = time.perf_counter() - coloc_render_started_s2
                                summary_mat_s2 = (
                                    aggregate_matrix_by_annotation(sub_mat_s2)
                                    if focus_scope_s2["grouped"]
                                    else sub_mat_s2
                                )
                                summary_factors_s2 = (
                                    list(summary_mat_s2.columns)
                                    if focus_scope_s2["grouped"]
                                    else displayed_focus_s2
                                )
                                summary_labels_s2 = (
                                    list(summary_mat_s2.columns)
                                    if focus_scope_s2["grouped"]
                                    else col_facs_s2
                                )
                                st.plotly_chart(
                                    apply_black_plot_text(
                                        generate_factor_overlap_by_group(
                                            tf_sub_mat=summary_mat_s2,
                                            tf_col_factors=summary_labels_s2,
                                            selected_factors=summary_factors_s2,
                                            row_groups=row_class_arr_s2.tolist(),
                                            row_color_map=class_color_map_s2,
                                            group_centers=sec2_centers,
                                            group_title="Statistical class",
                                            values_are_percent=bool(focus_scope_s2["grouped"]),
                                        )
                                    ),
                                    width="stretch",
                                    key="t8_s2_factor_group_summary",
                                )
                                st.caption(
                                    "Performance — current co-localization query/cache retrieval: "
                                    f"{coloc_query_seconds_s2:.2f} s · current heatmap render: "
                                    f"{coloc_render_seconds_s2:.2f} s"
                                )
                        else:
                            st.info("Run 3-Group Marker Discovery above first to evaluate candidate driver factors.")

                        final_sec2_results = st.session_state.get('t8_sec2_enrich_res')
                        if final_sec2_results is not None and not final_sec2_results.empty:
                            st.divider()
                            st.markdown("#### 📋 Consolidated Statistical-Group Enrichment Results")
                            statistical_display_source = build_enrichment_output(
                                final_sec2_results.sort_values(
                                    by=['Category', 'Log2OR'],
                                    ascending=[True, False],
                                ),
                                reference_database=st.session_state.get('t8_sec2_active_db'),
                            )
                            statistical_display_table = build_enrichment_display_table(
                                statistical_display_source,
                                grouping_column="Category",
                                grouping_label="Statistical Group",
                            )
                            _, statistical_table_download_col = st.columns([3, 1])
                            statistical_table_download_col.download_button(
                                "Download enrichment table (.CSV)",
                                data=statistical_display_table.to_csv(index=False).encode("utf-8"),
                                file_name="PeakSig_context_statistical_group_enrichment.csv",
                                mime="text/csv",
                                key="t8_download_statistical_enrichment_table",
                                width="stretch",
                                help="Download the complete displayed statistical-group enrichment table.",
                            )
                            st.dataframe(
                                statistical_display_table.head(1000).style.format(
                                    enrichment_display_formatters(statistical_display_table),
                                    na_rep="-",
                                ),
                                width="stretch",
                                hide_index=True,
                            )
