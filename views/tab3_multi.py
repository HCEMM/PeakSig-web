# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import io
import time
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.stats import chi2
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors

from config import db_config
from peaksig.exceptions import InputValidationError
from peaksig.heatmap_rendering import STATIC_HEATMAP_CELL_THRESHOLD, heatmap_cell_count, render_adaptive_heatmap
from peaksig.pattern_clustering import (
    PATTERN_DEFAULT_CUT_HEIGHT,
    PATTERN_DEFAULT_DEEP_SPLIT,
    PATTERN_DEFAULT_MAX_PATTERNS,
    cluster_patterns,
)
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_databases import render_database_selector
from peaksig.usage_metrics import UsageRun
from utils import (
    build_enrichment_output,
    build_enrichment_display_table,
    build_consensus_matrix_from_bytes,
    run_peaksig,
    load_database_mapping,
    add_fdr_qvalues,
    merge_track_metadata,
    enrichment_display_formatters,
)
from peaksig.ui_grouping import (
    add_bordered_boxplot_points,
    categorical_plot_height,
    is_single_observation_reference,
    render_cluster_enrichment_refinement,
    render_responsive_plotly_chart,
)
from peaksig.ui_shell import (
    persistent_file_uploader,
    render_reference_filters,
    render_sample_display_options,
    render_plotly_figure_downloads,
    render_runtime_notice,
)
from peaksig.heatmap_display import add_row_group_gaps, top_annotation_colors
from peaksig.example_workflows import (
    activate_example,
    render_example_banner,
    render_example_download,
)
from views.focused_validation import render_cluster_focused_validation


PATTERN_HEATMAP_COLUMN_FONT_SIZE = 16
PATTERN_HEATMAP_TITLE_FONT_SIZE = 20
PATTERN_HEATMAP_LEGEND_FONT_SIZE = 14
PATTERN_HEATMAP_LEGEND_TITLE_FONT_SIZE = 15
PATTERN_HEATMAP_LEGEND_MARKER_SIZE = 12
PATTERN_TILESIG_ROW_LIMIT = 2_000


def _render_pattern_download(host, label, name, mime, key, build, *, token=None):
    """Prepare large exports only when requested, scoped to the current session."""
    cache_key = f"mb_pattern_download_{key}"
    if token is None:
        contents = build()
    else:
        cached = st.session_state.get(cache_key)
        if host.button(
            label.replace("Download", "Prepare"),
            key=f"_peaksig_transient_widget::mb_{key}_prepare",
        ):
            with st.spinner("Preparing download…"):
                cached = (token, build())
                st.session_state[cache_key] = cached
        if cached is None or cached[0] != token:
            return
        contents = cached[1]
    host.download_button(label, contents, name, mime, key=f"_peaksig_transient_widget::mb_{key}_download", on_click="ignore")


def _prototype_bed_archive(assignments):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for group in sorted(assignments["cluster"].unique()):
            peaks = assignments.loc[assignments["cluster"] == group, "peak_id"]
            coords = peaks.str.extract(r"([^:]+):(\d+)-(\d+)")
            coords[0] = coords[0].map(lambda chrom: chrom if not isinstance(chrom, str) or chrom.startswith("chr") else f"chr{chrom}")
            name = f"prototype_{group}_peaks.bed" if group else "unassigned_peaks.bed"
            archive.writestr(name, coords.to_csv(sep="\t", header=False, index=False))
    return output.getvalue()


def _pattern_archive(result, samples):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        counts = result.pattern_table().sort_values("peak_count", ascending=False, kind="stable")
        archive.writestr("pattern_counts.tsv", counts.to_csv(sep="\t", index=False))
        with archive.open("binary_patterns.tsv", "w") as handle, io.TextIOWrapper(handle, encoding="utf-8", newline="") as stream:
            batch_rows = max(1, 2_000_000 // result.n_samples)
            for start in range(0, len(result.occurrences), batch_rows):
                ids = np.arange(start, min(start + batch_rows, len(result.occurrences)))
                frame = pd.DataFrame(result.binary(ids), columns=samples, index=pd.Index(ids + 1, name="pattern_id"))
                frame.to_csv(stream, sep="\t", header=start == 0)
    return output.getvalue()


def render_tab3(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🗂️ Pattern Enrichment")
            st.info(
                "**Modality Notice:** All analyses in this tab operate on **binary presence/absence profiles** "
                "($1 = \\text{present}, 0 = \\text{absent}$). Any uploaded file format is automatically converted into a consolidated binary consensus matrix."
            )

        for k in ['mb_s1_time', 'mb_s2_time', 'mb_s3_time']:
            if k not in st.session_state:
                st.session_state[k] = 0.0

        # =====================================================================
        # STEP 1: MULTI-MODAL FILE INGESTION & METADATA UPLOAD
        # =====================================================================
        if 'mb_uploader_counter' not in st.session_state:
            st.session_state['mb_uploader_counter'] = 0
        example_upload_key_mb = f"mb_beds_in_{st.session_state['mb_uploader_counter']}"
        metadata_upload_key_mb = f"mb_meta_upload_{st.session_state['mb_uploader_counter']}"

        step_title_col, example_one_col, example_two_col, download_col = st.columns(
            [2.7, 1, 1, 1.15], vertical_alignment="center"
        )
        step_title_col.subheader("⚡ Step 1: Build Binary Matrix")
        common_pattern_state = {
            "mb_input_mode_choice": "Process Multiple BED Files (Merge into Binary Matrix)",
            "mb_infer_cohort_check": False,
            "mb_label_mode_choice": "Full Name",
            "mb_id_col_choice": "Sample_ID",
            "mb_grp_col_choice": "Cohort",
            "mb_lbl_col_choice": "Display_Label",
            "mb_top_annotation_fields": [],
            "mb_clustering_method": "K-Means (Default)",
            "mb_kmeans_k": 2,
            "mb_seed_s2": 42,
            "mb_min_k": 2,
            "mb_max_k": 6,
            "mb_max_patterns": PATTERN_DEFAULT_MAX_PATTERNS,
            "mb_focused_preferred_factors": [],
            "mb_step1_done": False,
            "mb_step2_done": False,
            "mb_step3_done": False,
        }
        example_one_col.button(
            "🧪 Example 1: TF",
            key="mb_example_one_btn",
            width="stretch",
            on_click=activate_example,
            args=("pattern_tf",),
            kwargs={
                "description_key": "mb_example_id",
                "upload_key": example_upload_key_mb,
                "metadata_upload_key": metadata_upload_key_mb,
                "state_values": {
                    **common_pattern_state,
                    "mb_min_k": 3,
                    "mb_db_choice_context": "All",
                    "mb_db_choice_assay": "All",
                    "mb_db_choice": "Cistrome Tranfac",
                    "mb_boxplot_min_row_n": 3,
                    "mb_boxplot_split": "None",
                    "mb_focused_preferred_factors": ["TTF1", "TP63"],
                },
                "clear_keys": (
                    "mb_consensus_df",
                    "mb_cluster_df",
                    "mb_enrich_res",
                    "mb_heatmap_fig",
                ),
                "clear_prefixes": ("mb_step3_detail_", "mb_focused_"),
                "pending_keys": (
                    "mb_example_pending_build",
                    "mb_example_pending_cluster",
                    "mb_example_pending_enrich",
                    "mb_focused_example_pending_build",
                ),
                "highlight_keys": (
                    example_upload_key_mb,
                    metadata_upload_key_mb,
                    "mb_input_mode_choice",
                    "mb_id_col_choice",
                    "mb_grp_col_choice",
                    "mb_lbl_col_choice",
                    "mb_clustering_method",
                    "mb_kmeans_k",
                    "mb_seed_s2",
                    "mb_min_k",
                    "mb_max_k",
                    "mb_max_patterns",
                    "mb_db_choice_context",
                    "mb_db_choice_assay",
                    "mb_db_choice",
                    "mb_boxplot_min_row_n",
                    "mb_focused_factors",
                ),
            },
        )
        example_two_col.button(
            "🧪 Example 2: H3K27ac",
            key="mb_example_two_btn",
            width="stretch",
            on_click=activate_example,
            args=("pattern_histone",),
            kwargs={
                "description_key": "mb_example_id",
                "upload_key": example_upload_key_mb,
                "metadata_upload_key": metadata_upload_key_mb,
                "state_values": {
                    **common_pattern_state,
                    "mb_db_choice_context": "All",
                    "mb_db_choice_assay": "All",
                    "mb_db_choice": "ENCODE Histone",
                    "mb_step3_detail_factor::default": "H3K27ac",
                    "mb_step3_detail_group::default::H3K27ac": "broad_organ",
                    "mb_boxplot_split": "Cancer status",
                },
                "clear_keys": (
                    "mb_consensus_df",
                    "mb_cluster_df",
                    "mb_enrich_res",
                    "mb_heatmap_fig",
                    "mb_focused_preferred_factors",
                ),
                "clear_prefixes": ("mb_step3_detail_", "mb_focused_"),
                "pending_keys": (
                    "mb_example_pending_build",
                    "mb_example_pending_cluster",
                    "mb_example_pending_enrich",
                    "mb_focused_example_pending_build",
                ),
                "highlight_keys": (
                    example_upload_key_mb,
                    metadata_upload_key_mb,
                    "mb_input_mode_choice",
                    "mb_id_col_choice",
                    "mb_grp_col_choice",
                    "mb_lbl_col_choice",
                    "mb_clustering_method",
                    "mb_kmeans_k",
                    "mb_seed_s2",
                    "mb_min_k",
                    "mb_max_k",
                    "mb_max_patterns",
                    "mb_db_choice_context",
                    "mb_db_choice_assay",
                    "mb_db_choice",
                    "mb_step3_detail_factor::default",
                    "mb_step3_detail_group::default::H3K27ac",
                    "mb_boxplot_split",
                    "mb_focused_factors",
                ),
            },
        )
        with download_col:
            render_example_download("pattern_tf")

        input_source = st.radio(
            "Choose Input Format to Binarize",
            options=[
                "Process Multiple BED Files (Merge into Binary Matrix)",
                "Load Pre-computed Binary Matrix (.csv/.tsv/.txt)",
                "Process Continuous Pseudobulk Matrix (Dynamic Binarization)"
            ],
            horizontal=True,
            key="mb_input_mode_choice",
            help="Choose whether PeakSig builds a binary peak matrix from BED files or loads an existing matrix.",
        )

        uploaded_multi_beds = []
        uploaded_matrix_file = None
        uploaded_pb_file = None

        if input_source == "Process Multiple BED Files (Merge into Binary Matrix)":
            uploaded_multi_beds = persistent_file_uploader(
                "Upload Sample BED Files (hg38)",
                type=["bed", "narrowPeak", "broadPeak"],
                accept_multiple_files=True,
                show_restored_file_names=False,
                key=example_upload_key_mb,
                help="Upload 2 or more sample BED files to construct the binary consensus matrix."
            )
        elif input_source == "Load Pre-computed Binary Matrix (.csv/.tsv/.txt)":
            uploaded_matrix_file = persistent_file_uploader(
                "Upload Binary Matrix File",
                type=["csv", "tsv", "txt", "gz"],
                show_restored_file_names=False,
                key=f"mb_binary_file_{st.session_state['mb_uploader_counter']}"
            )
        else:
            uploaded_pb_file = persistent_file_uploader(
                "Upload Continuous Pseudobulk Matrix (TSV, CSV, or .GZ)",
                type=["tsv", "csv", "txt", "gz"],
                show_restored_file_names=False,
                key=f"mb_cont_file_{st.session_state['mb_uploader_counter']}"
            )

            if uploaded_pb_file is not None:
                try:
                    sep = "," if uploaded_pb_file.name.endswith((".csv", ".csv.gz")) else "\t"
                    df_raw = pd.read_csv(uploaded_pb_file, sep=sep, index_col=0)
                    df_raw.index = df_raw.index.astype(str).str.strip()
                    df_raw.columns = df_raw.columns.astype(str).str.strip()

                    # 1 & 2. Automatic check for pre-normalized data + user override checkbox
                    raw_vals = df_raw.values
                    finite_vals = raw_vals[np.isfinite(raw_vals)]
                    q99 = float(np.percentile(finite_vals, 99.9)) if len(finite_vals) > 0 else 0.0
                    min_val = float(np.nanmin(raw_vals)) if len(finite_vals) > 0 else 0.0
                    is_float = not np.issubdtype(df_raw.values.dtype, np.integer)

                    auto_detected_log = bool(min_val < 0 or (q99 <= 25.0 and is_float))

                    if auto_detected_log:
                        st.info(
                            f"ℹ️ **Data Check:** Matrix appears to be log-scaled / normalized already "
                            f"(99.9th percentile: {q99:.2f}, Min: {min_val:.2f})."
                        )

                    col_norm1, col_norm2 = st.columns([1.5, 2.5])
                    apply_log_norm = col_norm1.checkbox(
                        "Apply Log2(CPM + 1) scaling",
                        value=not auto_detected_log,
                        key="mb_pb_apply_log_scaling",
                        help="Uncheck if the matrix is already log-transformed or normalized."
                    )

                    if auto_detected_log and apply_log_norm:
                        col_norm2.caption("⚠️ Scaling is forced ON despite log/normalized values being detected.")
                    elif not apply_log_norm:
                        col_norm2.caption("ℹ️ Skipping Log2(CPM + 1) scaling; using raw/pre-normalized values as-is.")

                    if apply_log_norm:
                        lib_sizes = df_raw.sum(axis=0).replace(0, 1)
                        cpm = df_raw.div(lib_sizes, axis=1) * 1e6
                        log2_pb_df = np.log2(cpm + 1.0)
                    else:
                        log2_pb_df = df_raw.astype(float).copy()

                    st.markdown("#### 📉 Pseudobulk Signal Intensity Curves & Filtering Strategy")

                    # 4. Filter Strategy Selection
                    strategy_choice = st.radio(
                        "Select Binarization Strategy",
                        options=[
                            "Percentile Cutoff (Filters every column individually)",
                            "Top-K Peaks (Filters every column individually)",
                            "Global Signal Cutoff (Universal Y-axis value for all columns)"
                        ],
                        horizontal=False,
                        key="mb_pb_bin_strategy_radio",
                        help="Choose how continuous sample signals are converted into binary accessible/inactive states.",
                    )

                    col_s1, col_s2 = st.columns(2)
                    n_peaks = len(log2_pb_df)

                    if "Percentile" in strategy_choice:
                        pct_threshold = col_s1.slider(
                            "Signal Percentile Threshold",
                            min_value=1.0, max_value=99.0, value=75.0, step=1.0,
                            key="mb_pb_pct_slider",
                            help="Peaks below this percentile in a given sample are set to 0. (e.g. 75th percentile retains top 25%)."
                        )
                        bin_cutoff_floor = col_s2.number_input(
                            "Min Absolute Floor (Y-axis Signal)",
                            min_value=0.0, max_value=20.0, value=1.0, step=0.1,
                            key="mb_bin_cutoff_floor",
                            help="Baseline safety floor. Prevents background noise from being called active (1)."
                        )
                    elif "Top-K" in strategy_choice:
                        top_k_peaks = col_s1.number_input(
                            "Number of Active Peaks per Sample (Top-K)",
                            min_value=100, max_value=n_peaks, value=min(5000, n_peaks), step=500,
                            key="mb_top_k_input",
                            help="Retains exactly the top K highest-signal peaks individually in each column."
                        )
                        bin_cutoff_floor = col_s2.number_input(
                            "Min Absolute Floor (Y-axis Signal)",
                            min_value=0.0, max_value=20.0, value=0.0, step=0.1,
                            key="mb_bin_cutoff_floor_topk",
                            help="Peaks must also have signal above this floor to be called active."
                        )
                    else:
                        global_y_cutoff = col_s1.number_input(
                            "Global Y-axis Signal Cutoff",
                            min_value=float(np.floor(log2_pb_df.min().min())),
                            max_value=float(np.ceil(log2_pb_df.max().max())),
                            value=1.0, step=0.1,
                            key="mb_global_y_cutoff_input",
                            help="Universal cutoff applied across all columns."
                        )

                    # 3. Log Rank-Intensity Curves: Ascending Rank (1..N), Linear X-Axis
                    sample_stride = max(1, n_peaks // 2000)
                    ranks = np.arange(1, n_peaks + 1, sample_stride)

                    fig_curve = go.Figure()
                    col_cutoffs = {}

                    for col in log2_pb_df.columns:
                        # Ascending order (lowest to highest signal)
                        vals_sorted = np.sort(log2_pb_df[col].values)

                        if "Percentile" in strategy_choice:
                            c_cutoff = float(np.percentile(log2_pb_df[col].values, pct_threshold))
                            col_cutoffs[col] = max(c_cutoff, float(bin_cutoff_floor))
                        elif "Top-K" in strategy_choice:
                            # In ascending array, the cutoff rank is N - K
                            k_idx = max(0, n_peaks - int(top_k_peaks))
                            c_cutoff = float(vals_sorted[k_idx])
                            col_cutoffs[col] = max(c_cutoff, float(bin_cutoff_floor))
                        else:
                            col_cutoffs[col] = float(global_y_cutoff)

                        fig_curve.add_trace(go.Scatter(
                            x=ranks,
                            y=vals_sorted[::sample_stride],
                            mode='lines',
                            name=str(col),
                            line=dict(width=1.8),
                            hovertemplate=f"<b>{col}</b><br>Rank: %{{x:,}}<br>Signal: %{{y:.2f}}<br>Cutoff: {col_cutoffs[col]:.2f}<extra></extra>"
                        ))

                    # Mean/reference line on plot
                    ref_line_val = float(np.mean(list(col_cutoffs.values()))) if col_cutoffs else 1.0
                    fig_curve.add_hline(
                        y=ref_line_val,
                        line_dash="dash",
                        line_color="#E74C3C",
                        line_width=2,
                        annotation_text=f"Mean Cutoff: {ref_line_val:.2f}",
                        annotation_position="top left"
                    )

                    fig_curve.update_layout(
                        title=dict(
                            text=f"<b>Sample Signal Intensity Curves</b> ({n_peaks:,} total peaks)",
                            font=dict(size=13, color="#111111")
                        ),
                        xaxis=dict(title="Peak Rank", type="linear", showgrid=True),
                        yaxis=dict(title="Signal Intensity Log2(CPM+1)", showgrid=True),
                        template="plotly_white",
                        height=380,
                        margin=dict(l=60, r=40, t=50, b=50),
                        legend=dict(font=dict(size=9), maxheight=200)
                    )

                    st.plotly_chart(apply_black_plot_text(fig_curve), width="stretch")

                    # Cache temporary values for ingestion
                    st.session_state['mb_temp_pb_log2'] = log2_pb_df
                    st.session_state['mb_temp_col_cutoffs'] = col_cutoffs

                except Exception as ep:
                    st.error(f"Error reading pseudobulk file: {ep}")

        with st.expander("Sample labels & metadata (optional)", key="mb_sample_options"):
            annotation_col_mb, sample_display_host_mb = st.columns([1, 1.7], gap="small")
            with annotation_col_mb:
                meta_file_mb = persistent_file_uploader(
                    "Sample metadata (CSV/TSV)",
                    type=["tsv", "csv", "txt"],
                    show_restored_file_names=False,
                    key=metadata_upload_key_mb,
                    help="Include a sample ID matching the matrix columns and optional cohort, display label, or other annotations. Build the matrix after uploading the file.",
                )

        action_row_mb = st.container(horizontal=True, gap="small")
        submit_build = action_row_mb.button(
            "🔨 Ingest & Build Matrix", type="primary", key="mb_build_main_btn"
        ) or st.session_state.pop("mb_example_pending_build", False)
        if action_row_mb.button("🗑️ Reset All Inputs", key="mb_reset_btn_main"):
            st.session_state['mb_uploader_counter'] += 1
            for k in ['mb_consensus_df', 'mb_raw_meta_df', 'mb_custom_metadata', 'mb_cluster_df', 'mb_heatmap_fig',
                      'mb_display_matrix', 'mb_display_groups',
                      'mb_enrich_res', 'mb_step1_done', 'mb_step2_done', 'mb_step3_done']:
                st.session_state[k] = None if 'df' in k or 'meta' in k or 'res' in k or 'fig' in k or 'matrix' in k else False
            for k in [key for key in st.session_state if key.startswith("mb_focused_")]:
                st.session_state.pop(k, None)
            st.session_state.pop("mb_example_id", None)
            st.session_state.pop("mb_example_pending_build", None)
            st.session_state.pop("mb_example_pending_cluster", None)
            st.session_state.pop("mb_example_pending_enrich", None)
            st.session_state.pop("mb_focused_example_pending_build", None)
            st.rerun()

        if submit_build:
            t0 = time.time()
            try:
                consensus_df = None

                if input_source == "Process Multiple BED Files (Merge into Binary Matrix)":
                    if not uploaded_multi_beds or len(uploaded_multi_beds) < 2:
                        st.warning("⚠️ Please upload at least 2 BED files to construct a consensus matrix.")
                        st.stop()
                    with st.spinner("Merging peak intervals into binary matrix..."):
                        consensus_df = build_consensus_matrix_from_bytes(uploaded_multi_beds)
                        consensus_df = (consensus_df > 0).astype(np.uint8)
                        st.session_state['mb_data_modality'] = "binary_beds"

                elif input_source == "Load Pre-computed Binary Matrix (.csv/.tsv/.txt)":
                    if not uploaded_matrix_file:
                        st.warning("⚠️ Please select a matrix file to upload.")
                        st.stop()
                    sep = "," if uploaded_matrix_file.name.endswith((".csv", ".csv.gz")) else "\t"
                    df_in = pd.read_csv(uploaded_matrix_file, sep=sep, index_col=0)
                    df_in.index = df_in.index.astype(str).str.strip()
                    df_in.columns = df_in.columns.astype(str).str.strip()
                    consensus_df = (df_in.fillna(0) > 0).astype(np.uint8)
                    st.session_state['mb_data_modality'] = "binary_matrix"

                else:
                    if not uploaded_pb_file:
                        st.warning("⚠️ Please select a pseudobulk matrix file to process.")
                        st.stop()

                    log2_df = st.session_state.get('mb_temp_pb_log2')
                    if log2_df is None:
                        sep = "," if uploaded_pb_file.name.endswith((".csv", ".csv.gz")) else "\t"
                        df_raw = pd.read_csv(uploaded_pb_file, sep=sep, index_col=0)
                        df_raw.index = df_raw.index.astype(str).str.strip()
                        df_raw.columns = df_raw.columns.astype(str).str.strip()
                        lib_sizes = df_raw.sum(axis=0).replace(0, 1)
                        cpm = df_raw.div(lib_sizes, axis=1) * 1e6
                        log2_df = np.log2(cpm + 1.0)

                    col_cutoffs = st.session_state.get('mb_temp_col_cutoffs', {})

                    # Binarize each column individually according to its calculated cutoff
                    binary_mat = pd.DataFrame(0, index=log2_df.index, columns=log2_df.columns, dtype=np.uint8)
                    for col in log2_df.columns:
                        thresh = col_cutoffs.get(col, 1.0)
                        binary_mat[col] = (log2_df[col] >= thresh).astype(np.uint8)

                    # Drop peaks inactive across all samples
                    consensus_df = binary_mat[binary_mat.sum(axis=1) > 0]
                    st.session_state['mb_data_modality'] = "binarized_continuous"

                st.session_state['mb_consensus_df'] = consensus_df

                if meta_file_mb is not None:
                    try:
                        m_sep = "," if meta_file_mb.name.endswith(".csv") else "\t"
                        raw_meta = pd.read_csv(meta_file_mb, sep=m_sep)
                        raw_meta.columns = [str(c).strip() for c in raw_meta.columns]
                        st.session_state['mb_raw_meta_df'] = raw_meta
                    except Exception as em:
                        st.warning(f"⚠️ Could not parse annotation table: {em}")
                        st.session_state['mb_raw_meta_df'] = None
                else:
                    st.session_state['mb_raw_meta_df'] = None

                st.session_state['mb_step1_done'] = True
                st.session_state['mb_step2_done'] = False
                st.session_state['mb_step3_done'] = False
                st.success(
                    f"✅ Binary Matrix Ready: **{consensus_df.shape[0]:,} peaks** across **{consensus_df.shape[1]} samples**."
                )
            except Exception as e:
                st.error(f"🚨 Matrix Ingestion Error: {e}")
            finally:
                st.session_state['mb_s1_time'] = time.time() - t0

        # ---------------------------------------------------------------------
        # SAMPLE NAMING & COHORT ANNOTATION CONTROLS
        # ---------------------------------------------------------------------
        if not st.session_state.get('mb_step1_done'):
            render_runtime_notice()

        if st.session_state.get('mb_step1_done') and st.session_state.get('mb_consensus_df') is not None:
            consensus_df = st.session_state['mb_consensus_df']
            mat_cols = list(consensus_df.columns)
            raw_meta = st.session_state.get('mb_raw_meta_df')

            if raw_meta is not None:
                col_m1, col_m2, col_m3 = sample_display_host_mb.columns(3, gap="small")
                id_col = col_m1.selectbox(
                    "Sample ID",
                    options=list(raw_meta.columns),
                    index=0,
                    key="mb_id_col_choice",
                    help="Select the metadata column whose values match the matrix sample names.",
                )

                remaining_cols = [c for c in raw_meta.columns if c != id_col]
                group_col = col_m2.selectbox("Cohort / group",
                                             options=["None (All Samples)"] + remaining_cols,
                                             index=1 if remaining_cols else 0, key="mb_grp_col_choice",
                                             help="Select the metadata field used for the heatmap's top annotation colors.")
                label_col = col_m3.selectbox("Display label",
                                             options=["Sample ID (Keep Matrix ID)"] + remaining_cols, index=0,
                                             key="mb_lbl_col_choice",
                                             help="Select the metadata field used to label displayed sample columns.")

                annotation_columns = sample_display_host_mb.multiselect(
                    "Additional heatmap annotations",
                    options=[column for column in remaining_cols if column != group_col],
                    max_selections=6,
                    key="mb_top_annotation_fields",
                    help="Add one color strip per selected metadata column. These labels do not affect clustering.",
                )
                m_lookup = raw_meta.copy()
                m_lookup[id_col] = m_lookup[id_col].astype(str).str.strip()
                m_lookup = m_lookup.drop_duplicates(subset=id_col)
                m_lookup.set_index(id_col, inplace=True)

                parsed_meta_df = pd.DataFrame(index=m_lookup.index)
                parsed_meta_df['Group'] = m_lookup[group_col].astype(
                    str) if group_col != "None (All Samples)" else "All Samples"
                parsed_meta_df['Display_Label'] = m_lookup[label_col].astype(
                    str) if label_col != "Sample ID (Keep Matrix ID)" else m_lookup.index.astype(str)
                st.session_state['mb_custom_metadata'] = parsed_meta_df
                st.session_state["mb_top_annotations"] = m_lookup[annotation_columns]

            else:
                st.session_state['mb_custom_metadata'] = None
                st.session_state["mb_top_annotations"] = None
                render_sample_display_options(
                    key_prefix="mb",
                    container=sample_display_host_mb,
                    sample_names=mat_cols,
                    compact=True,
                )

            # Download Consensus Matrix
            _render_pattern_download(
                action_row_mb, "📥 Download Consensus Matrix (.CSV)", "PeakSig_Consensus_Matrix.csv",
                "text/csv", "consensus", lambda: consensus_df.to_csv().encode("utf-8"),
                token=id(consensus_df) if consensus_df.size > 2_000_000 else None,
            )
        else:
            pending_sample_names = [file.name for file in uploaded_multi_beds] or ["Sample_1"]
            render_sample_display_options(
                key_prefix="mb",
                container=sample_display_host_mb,
                sample_names=pending_sample_names,
                compact=True,
            )

        render_example_banner("mb_example_id")

        # =====================================================================
        # STEP 2: PROTOTYPE ASSIGNMENT & BINARY MATRIX HEATMAP
        # =====================================================================
        if st.session_state.get('mb_step1_done') and st.session_state.get('mb_consensus_df') is not None:
            consensus_df = st.session_state['mb_consensus_df']
            n_samples = consensus_df.shape[1]

            st.subheader("🔬 Step 2: Prototype Assignment & Binary Landscape Heatmap")

            available_methods = ["K-Means (Default)", "Dynamic Tree Cut (DTC)"]

            current_method_choice = st.session_state.get("mb_clustering_method", "K-Means (Default)")
            if current_method_choice not in available_methods:
                current_method_choice = "K-Means (Default)"
                st.session_state["mb_clustering_method"] = current_method_choice
            default_idx = available_methods.index(
                current_method_choice) if current_method_choice in available_methods else 0

            if current_method_choice == "Dynamic Tree Cut (DTC)":
                col_c1, col_c2, col_c3, col_c4 = st.columns([1.5, 1.8, 1.2, 1.0])

                selected_method = col_c1.selectbox(
                    "Prototype Discovery Method",
                    options=available_methods,
                    index=default_idx,
                    key="mb_clustering_method",
                    help="Choose the algorithm used to group peaks with similar binary sample patterns.",
                )

                dtc_criterion = col_c2.selectbox(
                    "Cut Criterion",
                    options=["Tree Height (distance)", "Target Count (maxclust)", "Local Jump (inconsistent)"],
                    index=0,
                    key="mb_dtc_criterion",
                    help="Choose how the hierarchical tree is divided into prototypes.",
                )

                if dtc_criterion == "Tree Height (distance)":
                    dtc_cut = col_c3.slider(
                        "Cut Height",
                        min_value=0.10, max_value=0.90, value=PATTERN_DEFAULT_CUT_HEIGHT, step=0.01,
                        key="mb_dtc_cut_slider_v5",
                        help="Lower cut heights generally produce more and smaller prototypes.",
                    )
                    dtc_target_k = None
                elif dtc_criterion == "Target Count (maxclust)":
                    dtc_target_k = col_c3.number_input("Target (k)", 2, 30, 6, 1, key="mb_dtc_target_k", help="Request an approximate maximum number of prototypes.")
                    dtc_cut = None
                else:
                    dtc_cut = col_c3.slider("Inconsistency", 0.5, 3.0, 1.5, 0.1, key="mb_dtc_incon_slider", help="Set the local linkage-jump threshold used to split the tree.")
                    dtc_target_k = None

                dtc_linkage = col_c4.selectbox(
                    "Linkage",
                    options=["ward", "average", "complete"],
                    index=0,
                    key="mb_dtc_linkage",
                    help="Choose how distances between prototype groups are combined.",
                )

                col_sub1, col_sub2, col_sub3, col_sub4 = st.columns([1.5, 1.1, 1.0, 1.4])
                deep_split = col_sub1.slider(
                    "DeepSplit Sensitivity", 0, 4, PATTERN_DEFAULT_DEEP_SPLIT, 1,
                    key="mb_dtc_deepsplit_v2", help="Higher values favor finer subdivision of large prototype groups.",
                )
                min_cluster_size = col_sub2.number_input("Min Prototype Size", 10, 2000, 150, 25, key="mb_dtc_minsize_v4", help="Prototype groups smaller than this threshold are pruned or reassigned.")
                random_seed = col_sub3.number_input(
                    "Analysis seed",
                    value=42,
                    key="mb_seed_s2",
                    help="Use the same seed to reproduce clustering.",
                )

                with col_sub4:
                    st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
                    reassign_small = st.checkbox("Merge Pruned to Nearest", value=True, key="mb_dtc_reassign_small", help="Assign peaks from pruned small groups to the nearest retained prototype.")

            else:
                col_c1, col_c2, col_c3 = st.columns([1.5, 1.5, 1.0])
                selected_method = col_c1.selectbox(
                    "Prototype Discovery Method",
                    options=available_methods,
                    index=default_idx,
                    key="mb_clustering_method",
                    help=(
                        "K-means clusters the raw binary peak-by-sample profiles directly. "
                        "Dynamic Tree Cut uses a reduced representation for hierarchical clustering."
                    ),
                )

                if selected_method == "K-Means (Default)":
                    k_val = col_c2.number_input(
                        "Number of Prototypes (k)",
                        min_value=2, max_value=30, value=3, step=1,
                        key="mb_kmeans_k",
                        help="Set the number of prototypes created by K-means.",
                    )
                    min_cluster_size = 1
                random_seed = col_c3.number_input(
                    "Analysis seed",
                    value=42,
                    key="mb_seed_s2",
                    help="Use the same seed to reproduce clustering.",
                )

            col_f1, col_f2, col_f3 = st.columns(3)
            min_over_k = col_f1.number_input("Min Active Samples per Peak", 1, n_samples, min(2, n_samples), step=1, key="mb_min_k", help="Exclude peaks active in fewer than this many samples before clustering.")
            max_over_k = col_f2.number_input("Max Active Samples per Peak", 1, n_samples, n_samples, step=1, key="mb_max_k", help="Exclude peaks active in more than this many samples before clustering.")
            max_patterns = col_f3.number_input(
                "Maximum patterns to analyze",
                min_value=1,
                max_value=25_000,
                value=PATTERN_DEFAULT_MAX_PATTERNS,
                step=1000,
                key="mb_max_patterns",
                help="Fit on this many of the most frequent distinct binary patterns. All eligible peaks remain in the output.",
            )
            with st.expander("Assignment confidence"):
                confidence_col, margin_col = st.columns(2)
                min_similarity = confidence_col.slider(
                    "Minimum Jaccard similarity", 0.0, 1.0, 0.50, 0.01,
                    key="mb_pattern_min_similarity",
                    help="An out-of-fit pattern below this similarity to its best fitted match is unassigned.",
                )
                similarity_margin = margin_col.slider(
                    "Minimum lead over the next prototype", 0.0, 1.0, 0.05, 0.01,
                    key="mb_pattern_similarity_margin",
                    help="Leave a pattern unassigned if a different prototype is within this Jaccard margin of the best match.",
                )

            run_cluster_mb = st.button(
                "🚀 Assign Prototypes & Generate Heatmap",
                type="primary",
                key="mb_run_cluster_btn",
            ) or st.session_state.pop("mb_example_pending_cluster", False)
            if run_cluster_mb:
                with st.spinner("Assigning binary prototypes and organizing matrix..."), UsageRun("multi_sample"):
                    if min_over_k > max_over_k:
                        st.error("🚨 'Min Active Samples per Peak' cannot be greater than 'Max Active Samples per Peak'.")
                        st.stop()

                    is_dtc = selected_method == "Dynamic Tree Cut (DTC)"
                    criterion, cut = "distance", PATTERN_DEFAULT_CUT_HEIGHT
                    if is_dtc:
                        if dtc_criterion == "Target Count (maxclust)":
                            criterion, cut = "maxclust", int(dtc_target_k)
                        elif dtc_criterion == "Local Jump (inconsistent)":
                            criterion, cut = "inconsistent", float(dtc_cut)
                        else:
                            cut = float(dtc_cut)
                    try:
                        pattern_result = cluster_patterns(
                            consensus_df,
                            min_active=int(min_over_k), max_active=int(max_over_k),
                            max_patterns=int(max_patterns), method="dtc" if is_dtc else "kmeans",
                            k=int(k_val) if not is_dtc else 3, seed=int(random_seed),
                            linkage_method=dtc_linkage if is_dtc else "ward", criterion=criterion, cut=cut,
                            deep_split=int(deep_split) if is_dtc else 0,
                            min_size=int(min_cluster_size),
                            reassign_pruned=bool(reassign_small) if is_dtc else False,
                            minimum=float(min_similarity), margin=float(similarity_margin),
                        )
                    except InputValidationError as exc:
                        st.warning(str(exc))
                        st.stop()

                    peak_table = pattern_result.peak_table(consensus_df.index)
                    cluster_labels = peak_table["cluster"].to_numpy()
                    sort_order = np.lexsort((
                        peak_table["pattern_id"].to_numpy(),
                        -peak_table["pattern_occurrences"].to_numpy(),
                        np.where(cluster_labels == 0, np.inf, cluster_labels),
                    ))
                    peak_table = peak_table.iloc[sort_order].reset_index(drop=True)
                    ordered_clusters = peak_table["cluster"].to_numpy()
                    ordered_peaks = peak_table["peak_id"].to_numpy()
                    unique_clusters = np.unique(ordered_clusters)
                    n_clust = len(unique_clusters)

                    if 1 < n_samples <= 512:
                        col_dists = pdist(
                            pattern_result.binary(pattern_result.fit_ids).T,
                            metric="jaccard", w=pattern_result.occurrences[pattern_result.fit_ids],
                        )
                        col_links = linkage(np.nan_to_num(col_dists), method="average")
                        col_order = dendrogram(col_links, no_plot=True)["leaves"]
                    else:
                        col_order = list(range(n_samples))
                    ordered_samples = list(consensus_df.columns[col_order])
                    ordered_bin = consensus_df.iloc[pattern_result.peak_positions[sort_order], col_order]
                    profiles = pattern_result.prototype_profiles().iloc[:, col_order]
                    profiles.columns = ordered_samples
                    pattern_counts = pattern_result.pattern_table()
                    st.info(
                        f"{len(ordered_peaks):,} eligible peaks had {len(pattern_counts):,} distinct binary patterns; "
                        f"{len(pattern_result.fit_ids):,} patterns were used to fit prototypes. "
                        f"{np.count_nonzero(ordered_clusters == 0):,} peaks are unassigned."
                    )

                    set1_cmap = plt.get_cmap('Set1')
                    set1_colors = [matplotlib.colors.to_hex(set1_cmap(i)) for i in range(9)]
                    if n_clust > 9:
                        set2_cmap = plt.get_cmap('Dark2')
                        set1_colors += [matplotlib.colors.to_hex(set2_cmap(i)) for i in range(8)]

                    cluster_hex_map = {}
                    for c_val in unique_clusters:
                        if c_val == 0:
                            cluster_hex_map[0] = "#CBD5E1"
                        else:
                            cluster_hex_map[c_val] = set1_colors[(int(c_val) - 1) % len(set1_colors)]

                    cluster_color_map = []
                    for i, c_val in enumerate(unique_clusters):
                        color = cluster_hex_map[c_val]
                        cluster_color_map.extend([[i / n_clust, color], [(i + 1) / n_clust, color]])

                    cluster_to_idx = {c: i for i, c in enumerate(unique_clusters)}
                    row_cluster_indices = np.array([cluster_to_idx[c] for c in ordered_clusters])

                    raw_col_names = list(ordered_samples)
                    n_cols = len(raw_col_names)
                    x_coords = list(range(n_cols))

                    meta_lookup = st.session_state.get('mb_custom_metadata')
                    display_col_names = []
                    sample_groups = []

                    if meta_lookup is not None:
                        for c in raw_col_names:
                            if c in meta_lookup.index:
                                display_col_names.append(str(meta_lookup.loc[c, 'Display_Label']))
                                sample_groups.append(str(meta_lookup.loc[c, 'Group']))
                            else:
                                display_col_names.append(str(c))
                                sample_groups.append("Unannotated")
                    else:
                        lbl_mode = st.session_state.get('mb_saved_label_mode', "Full Name")
                        c_delim = st.session_state.get('mb_saved_delim', "_")
                        c_indices = st.session_state.get('mb_saved_indices', [0, 1])
                        auto_group = st.session_state.get('mb_saved_auto_group', False)

                        for idx, c in enumerate(raw_col_names):
                            clean_c = str(c)
                            for ext in [".bed", ".narrowPeak", ".broadPeak"]:
                                if clean_c.endswith(ext):
                                    clean_c = clean_c[:-len(ext)]

                            parts = clean_c.split(c_delim) if c_delim in clean_c else [clean_c]

                            if auto_group:
                                sample_groups.append(parts[0] if len(parts) > 0 else "All Samples")
                            else:
                                sample_groups.append("All Samples")

                            if lbl_mode == "Custom Delimited Positions" and len(parts) > 1:
                                selected_parts = [parts[i] for i in c_indices if -len(parts) <= i < len(parts)]
                                disp = c_delim.join(selected_parts) if selected_parts else clean_c
                            else:
                                disp = clean_c if clean_c not in ["Tumor", "PBMC"] else f"{clean_c}_{idx + 1}"

                            display_col_names.append(disp)

                    truncated_x_ticks = []
                    for name in display_col_names:
                        if len(name) > 20:
                            truncated_x_ticks.append(f"{name[:10]}...{name[-7:]}")
                        else:
                            truncated_x_ticks.append(name)

                    unique_groups = sorted(list(dict.fromkeys(sample_groups)))
                    n_groups = len(unique_groups)

                    if n_groups == 1:
                        group_hex = ["#475569"]
                    else:
                        group_hex = top_annotation_colors(n_groups)

                    group_to_idx = {g: i for i, g in enumerate(unique_groups)}
                    col_group_indices = np.array([[group_to_idx[g] for g in sample_groups]])

                    group_color_map = []
                    for i, g_val in enumerate(unique_groups):
                        group_color_map.extend([[i / n_groups, group_hex[i]], [(i + 1) / n_groups, group_hex[i]]])

                    force_static = len(ordered_peaks) > PATTERN_TILESIG_ROW_LIMIT
                    make_hover = not force_static and ordered_bin.size <= STATIC_HEATMAP_CELL_THRESHOLD
                    grid_customdata = None
                    if make_hover:
                        grid_customdata = np.empty((len(ordered_clusters), n_cols, 4), dtype=object)
                        grid_customdata[:, :, 0] = display_col_names
                        grid_customdata[:, :, 1] = sample_groups
                        grid_customdata[:, :, 2] = np.asarray([
                            f"Prototype {group}" if group else "Unassigned (0)"
                            for group in ordered_clusters
                        ], dtype=object)[:, None]
                        grid_customdata[:, :, 3] = ordered_peaks.astype(str)[:, None]

                    extra_annotations = st.session_state.get("mb_top_annotations")
                    annotation_tracks = [] if extra_annotations is None else list(
                        extra_annotations.reindex(ordered_samples).items()
                    )
                    profile_row = 2 + len(annotation_tracks)
                    matrix_row = profile_row + 1
                    profile_rows = min(12, len(profiles))
                    profile_plot = profiles.head(profile_rows)
                    profile_height = max(36, 16 * profile_rows)
                    main_strip_axis, main_matrix_axis = 2 * matrix_row - 1, 2 * matrix_row
                    profile_axis = 2 * profile_row

                    fig_bin = make_subplots(
                        rows=matrix_row, cols=2,
                        row_heights=[15] * (1 + len(annotation_tracks)) + [profile_height, 520],
                        column_widths=[0.04, 0.96],
                        shared_xaxes=True,
                        # Keep the left prototype strip synchronized with the
                        # main heatmap during interactive box/lasso zooming.
                        shared_yaxes="rows",
                        horizontal_spacing=0.015,
                        vertical_spacing=0.009
                    )

                    fig_bin.add_trace(go.Heatmap(
                        z=col_group_indices,
                        x=x_coords,
                        y=["Group"],
                        colorscale=group_color_map,
                        zmin=-0.5,
                        zmax=n_groups - 0.5,
                        showscale=False,
                        customdata=np.array([[display_col_names[j], sample_groups[j]] for j in range(n_cols)]).reshape(1, n_cols, 2),
                        hovertemplate="<b>Sample:</b> %{customdata[0]}<br><b>Group:</b> %{customdata[1]}<extra></extra>"
                    ), row=1, col=2)

                    for row, (field, values) in enumerate(annotation_tracks, start=2):
                        labels = values.astype("string").fillna("Unannotated").replace("", "Unannotated").tolist()
                        categories = sorted(set(labels), key=str.casefold)
                        colors = top_annotation_colors(len(categories) + row)[row:]
                        lookup = {name: idx for idx, name in enumerate(categories)}
                        scale = [
                            [position, color]
                            for idx, color in enumerate(colors)
                            for position in (idx / len(colors), (idx + 1) / len(colors))
                        ]
                        fig_bin.add_trace(go.Heatmap(
                            z=[[lookup[name] for name in labels]], x=x_coords, y=[str(field)],
                            colorscale=scale, zmin=-0.5, zmax=len(colors) - 0.5, showscale=False,
                            text=[labels], hovertemplate=f"{field}: %{{text}}<extra></extra>",
                        ), row=row, col=2)
                        for label, color in zip(categories, colors):
                            fig_bin.add_trace(go.Scatter(
                                x=[None], y=[None], mode="markers",
                                name=str(label), legendgroup=f"sample-metadata-{row}",
                                legendgrouptitle_text=str(field),
                                marker=dict(symbol="square", size=PATTERN_HEATMAP_LEGEND_MARKER_SIZE, color=color),
                                showlegend=True,
                            ))

                    profile_labels = [f"P{group}" for group in profile_plot.index]
                    summary_scale = [[0, "#EAECEF"], [0.5, "#80AFCA"], [1, "#1B365D"]]
                    fig_bin.add_trace(go.Heatmap(
                        z=profile_plot.to_numpy(), x=x_coords, y=list(range(profile_rows)),
                        colorscale=summary_scale, zmin=0, zmax=1, showscale=False,
                        xgap=1 if n_cols <= 64 else 0, ygap=1,
                        text=np.repeat(np.asarray(profile_labels)[:, None], n_cols, axis=1),
                        hovertemplate="<b>%{text}</b><br>Member peaks present: %{z:.1%}<extra></extra>",
                    ), row=profile_row, col=2)
                    for pos, short_label in enumerate(profile_labels):
                        fig_bin.add_annotation(
                            xref=f"x{profile_axis} domain", yref=f"y{profile_axis}",
                            x=0, xanchor="right", xshift=-6, y=pos, yanchor="middle",
                            text=f"<b>{short_label}</b>", showarrow=False,
                            font=dict(size=11, color="#111111"),
                        )
                    for annotation_row in range(1, profile_row + 1):
                        annotation_axis = 2 * annotation_row
                        fig_bin.add_shape(
                            type="rect", xref=f"x{annotation_axis} domain", yref=f"y{annotation_axis} domain",
                            x0=0, x1=1, y0=0, y1=1, line=dict(color="#AAB6C3", width=1),
                        )
                    for level, color in zip(("0%", "50%", "100%"), ("#EAECEF", "#80AFCA", "#1B365D")):
                        fig_bin.add_trace(go.Scatter(
                            x=[None], y=[None], mode="markers", name=level,
                            marker=dict(symbol="square", size=PATTERN_HEATMAP_LEGEND_MARKER_SIZE, color=color),
                            legendgroup="prototype-profile", legendgrouptitle_text="Prototype profile (% peaks present)",
                            showlegend=True,
                        ))

                    fig_bin.add_trace(go.Heatmap(
                        z=row_cluster_indices.reshape(-1, 1),
                        x=["Cluster"],
                        y=list(range(len(ordered_clusters))),
                        colorscale=cluster_color_map,
                        zmin=-0.5,
                        zmax=n_clust - 0.5,
                        showscale=False,
                        hoverinfo="text",
                        text=[f"Prototype {c}" if c != 0 else "Unassigned (0)" for c in ordered_clusters] if make_hover else None,
                        hovertemplate="<b>%{text}</b><extra></extra>"
                    ), row=matrix_row, col=1)

                    fig_bin.add_trace(go.Heatmap(
                        z=ordered_bin.values,
                        x=x_coords,
                        y=list(range(len(ordered_clusters))),
                        colorscale=[[0.0, '#EAECEF'], [0.5, '#EAECEF'], [0.5, '#1B365D'], [1.0, '#1B365D']],
                        zmin=0,
                        zmax=1,
                        showscale=False,
                        customdata=grid_customdata,
                        hovertemplate=(
                            "<b>Sample:</b> %{customdata[0]}<br>"
                            "<b>Group:</b> %{customdata[1]}<br>"
                            "<b>Cluster:</b> %{customdata[2]}<br>"
                            "<b>Peak:</b> %{customdata[3]}<br>"
                            "<b>Peak Rank:</b> %{y}<br>"
                            "<b>Overlap state:</b> %{z}<extra></extra>"
                        )
                    ), row=matrix_row, col=2)

                    add_row_group_gaps(
                        fig_bin,
                        ordered_clusters,
                        axis_pairs=((main_strip_axis, main_strip_axis), (main_matrix_axis, main_matrix_axis)),
                    )

                    # --- ADD PROTOTYPE NUMBERS TO COLOR BAR STRIP ---
                    cluster_centers = []
                    for c_val in unique_clusters:
                        c_indices = np.where(ordered_clusters == c_val)[0]
                        if len(c_indices) > 0:
                            cluster_centers.append({
                                'cluster': c_val,
                                'center': float(np.mean(c_indices)),
                                'text': f"P{c_val}" if c_val != 0 else "0"
                            })

                    for item in cluster_centers:
                        fig_bin.add_annotation(
                            xref=f"x{main_strip_axis}", yref=f"y{main_strip_axis}",
                            x="Cluster", y=item['center'],
                            text=f"<b>{item['text']}</b>",
                            showarrow=False,
                            font=dict(size=10, color="#FFFFFF" if item['cluster'] != 0 else "#333333"),
                            xanchor="center", yanchor="middle"
                        )

                    # --- DUMMY SCATTER TRACES FOR LEGEND ---
                    for i, g_val in enumerate(unique_groups):
                        fig_bin.add_trace(go.Scatter(
                            x=[None], y=[None], mode='markers',
                            marker=dict(
                                size=PATTERN_HEATMAP_LEGEND_MARKER_SIZE,
                                symbol='square',
                                color=group_hex[i],
                            ),
                            name=g_val, legendgroup="Group",
                            legendgrouptitle_text="Group",
                            legendgrouptitle_font=dict(
                                color="#111111",
                                size=PATTERN_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                            ),
                            showlegend=True
                        ))

                    fig_bin.add_trace(go.Scatter(
                        x=[None], y=[None], mode='markers',
                        marker=dict(
                            size=PATTERN_HEATMAP_LEGEND_MARKER_SIZE,
                            symbol='square',
                            color='#1B365D',
                        ),
                        name="1 (yes)", legendgroup="Overlap state",
                        legendgrouptitle_text="Overlap state",
                        legendgrouptitle_font=dict(
                            color="#111111",
                            size=PATTERN_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                        ),
                        showlegend=True
                    ))
                    fig_bin.add_trace(go.Scatter(
                        x=[None], y=[None], mode='markers',
                        marker=dict(
                            size=PATTERN_HEATMAP_LEGEND_MARKER_SIZE,
                            symbol='square',
                            color='#EAECEF',
                            line=dict(color='#CBD5E1', width=1),
                        ),
                        name="0 (no)", legendgroup="Overlap state",
                        showlegend=True
                    ))

                    for c_val in unique_clusters:
                        label_name = f"Prototype {c_val}" if c_val != 0 else "Unassigned (0)"
                        fig_bin.add_trace(go.Scatter(
                            x=[None], y=[None], mode='markers',
                            marker=dict(
                                size=PATTERN_HEATMAP_LEGEND_MARKER_SIZE,
                                symbol='square',
                                color=cluster_hex_map[c_val],
                            ),
                            name=label_name, legendgroup="Clusters",
                            legendgrouptitle_text="Prototypes" if c_val == unique_clusters[0] else None,
                            legendgrouptitle_font=dict(
                                color="#111111",
                                size=PATTERN_HEATMAP_LEGEND_TITLE_FONT_SIZE,
                            ) if c_val == unique_clusters[
                                0] else None,
                            showlegend=True
                        ))

                    if is_dtc:
                        method_info = f"DTC ({criterion}, {cut:g}; DeepSplit={deep_split})"
                    else:
                        method_info = f"K-Means ({np.count_nonzero(unique_clusters)} prototypes)"

                    # --- LAYOUT CONFIGURATION ---
                    fig_bin.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
                    fig_bin.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, autorange="reversed")
                    fig_bin.update_xaxes(
                        side="bottom", tickangle=-45, tickmode="array", tickvals=x_coords,
                        ticktext=truncated_x_ticks, showticklabels=n_cols <= 25,
                        tickfont=dict(color="#222222", size=PATTERN_HEATMAP_COLUMN_FONT_SIZE),
                        row=matrix_row, col=2,
                    )
                    fig_bin.update_layout(
                        title=dict(
                            text=f"Binary overlap patterns — {method_info} ({len(ordered_bin):,} peaks)",
                            font=dict(
                                color="#111111",
                                size=PATTERN_HEATMAP_TITLE_FONT_SIZE,
                            )
                        ),
                        height=660 + profile_height + 15 * len(annotation_tracks),
                        margin=dict(l=40, t=50, b=120, r=220),
                        template="plotly_white",
                        paper_bgcolor='white',
                        plot_bgcolor='white',
                        legend=dict(
                            y=1.0, x=1.02, yanchor="top", xanchor="left",
                            font=dict(
                                size=PATTERN_HEATMAP_LEGEND_FONT_SIZE,
                                color="#222222",
                            ),
                            bgcolor="rgba(255, 255, 255, 0.95)",
                            bordercolor="#E0E0E0", borderwidth=1
                        )
                    )
                    st.session_state['mb_cluster_df'] = peak_table
                    st.session_state["mb_pattern_result"] = pattern_result
                    st.session_state["mb_prototype_profiles"] = profiles
                    # Preserve all eligible rows in the displayed order for focused validation.
                    st.session_state['mb_display_matrix'] = ordered_bin
                    st.session_state['mb_display_groups'] = list(sample_groups)
                    st.session_state['mb_heatmap_fig'] = fig_bin
                    st.session_state["mb_pattern_plot_revision"] = st.session_state.get("mb_pattern_plot_revision", 0) + 1
                    st.session_state['mb_step2_done'] = True
                    st.session_state["mb_step3_done"] = False
                    st.session_state["mb_enrich_res"] = None
                    for old_key in list(st.session_state):
                        if old_key.startswith(("mb_focused_", "mb_pattern_download_")) and old_key not in {
                            "mb_focused_preferred_factors", "mb_focused_example_pending_build",
                        }:
                            st.session_state.pop(old_key, None)

            if st.session_state.get('mb_step2_done') and st.session_state.get('mb_heatmap_fig') is not None:
                proto_df = st.session_state['mb_cluster_df']
                if st.session_state.get("mb_prototype_profiles") is not None:
                    st.caption(
                        "The top mini heatmap shows the fraction of peaks present in each sample, "
                        "for up to 12 prototypes. Optional sample metadata strips appear above it."
                    )
                render_adaptive_heatmap(
                    st.session_state['mb_heatmap_fig'],
                    key="mb_primary_heatmap",
                    threshold=0 if len(proto_df) > PATTERN_TILESIG_ROW_LIMIT else STATIC_HEATMAP_CELL_THRESHOLD,
                    prefer_tilesig=True,
                    cache_token=st.session_state.get("mb_pattern_plot_revision"),
                )

                # Create large exports only when requested.
                figure_download, peak_download, bed_download, consensus_download, pattern_download = st.columns(5)
                figure = st.session_state["mb_heatmap_fig"]
                revision = st.session_state.get("mb_pattern_plot_revision")
                lazy_token = revision if len(proto_df) > 20_000 else None
                if len(proto_df) > PATTERN_TILESIG_ROW_LIMIT or heatmap_cell_count(figure) > STATIC_HEATMAP_CELL_THRESHOLD:
                    raster = st.session_state.get("_peaksig_static_heatmap::mb_primary_heatmap")
                    if raster is not None:
                        figure_download.download_button(
                            "Download static heatmap (.PNG)", raster["png"], "PeakSig_Binary_Landscape.png",
                            mime="image/png", key="_peaksig_transient_widget::mb_raster_landscape",
                            on_click="ignore",
                        )
                else:
                    render_plotly_figure_downloads(
                        figure, file_stem="PeakSig_Binary_Landscape", key_prefix="mb_binary_landscape",
                        width=1400, height=750, container=figure_download,
                    )

                _render_pattern_download(
                    peak_download, "📋 Download Peak Assignments (.CSV)", "PeakSig_Peak_Assignments.csv",
                    "text/csv", "assignments", lambda: proto_df.to_csv(index=False).encode("utf-8"), token=lazy_token,
                )
                _render_pattern_download(
                    bed_download, "📥 Download Prototype BEDs (.ZIP)", "binary_prototypes.zip", "application/zip",
                    "prototype_beds", lambda: _prototype_bed_archive(proto_df), token=lazy_token,
                )
                profiles = st.session_state.get("mb_prototype_profiles")
                if profiles is not None and not profiles.empty:
                    vectors = (profiles >= 0.5).astype(np.uint8)
                    vectors.index = [f"Prototype_{group}" for group in vectors.index]
                    _render_pattern_download(
                        consensus_download, "📥 Download Consensus Vectors (.TSV)", "prototype_consensus_vectors.tsv",
                        "text/tab-separated-values", "vectors", lambda: vectors.to_csv(sep="\t").encode("utf-8"),
                    )
                pattern_result = st.session_state.get("mb_pattern_result")
                if pattern_result is not None:
                    _render_pattern_download(
                        pattern_download, "📥 Download Patterns & Counts (.ZIP)", "PeakSig_Patterns.zip",
                        "application/zip", "pattern_archive",
                        lambda: _pattern_archive(pattern_result, consensus_df.columns), token=revision,
                    )

        # =====================================================================
        # STEP 3: PEAKSIG DRIVER DISCOVERY (ALL & INDIVIDUAL PROTOTYPES)
        # =====================================================================
        if st.session_state.get('mb_step2_done') and st.session_state.get('mb_cluster_df') is not None:
            st.divider()
            st.subheader("🎯 Step 3: Epigenetic Driver Discovery (PeakSig Enrichment)")
            st.info(
                "Identifies the specific transcription factors, histone marks, or cell-type markers "
                "associated with each prototype by comparing its peaks with the other assigned peaks. "
                "Unassigned peaks are not used in this comparison."
            )

            proto_df = st.session_state['mb_cluster_df']
            valid_prototypes = sorted([c for c in proto_df['cluster'].unique() if c != 0])
            target_prototypes = valid_prototypes
            st.caption(
                f"Each of the **{len(valid_prototypes)}** discovered patterns will be analyzed independently."
            )

            st.markdown("#### Reference collection")
            sel_db_mb = render_database_selector(
                "Reference database",
                key="mb_db_choice",
                database_config=db_config,
            )
            is_single_track_db_mb = is_single_observation_reference(sel_db_mb)
            default_min_tracks_mb = 1 if is_single_track_db_mb else 3
            min_db_peaks_mb, min_samp_mb = render_reference_filters(
                key_prefix=f"mb_reference_{sel_db_mb}",
                default_min_samples=default_min_tracks_mb,
                min_samples_key=f"mb_min_samp_{sel_db_mb}",
                database_name=sel_db_mb,
            )
            min_overlap = st.number_input(
                "Min query peak overlaps",
                value=10,
                min_value=1,
                key="mb_min_over",
                help="Retain reference tracks sharing at least this many query peaks with a prototype.",
            )

            run_enrichment_mb = st.button(
                "🚀 Run Prototype Marker Discovery",
                type="primary",
                key="mb_btn_run_enrich",
            ) or st.session_state.pop("mb_example_pending_enrich", False)
            if run_enrichment_mb:
                if not target_prototypes:
                    st.error("🚨 Please select at least one prototype to analyze.")
                elif len(valid_prototypes) < 2:
                    st.warning("Prototype enrichment needs at least two assigned prototypes for the comparison.")
                elif not sel_db_mb or sel_db_mb not in db_config:
                    st.error("🚨 Please select a valid database from the dropdown.")
                else:
                    t0 = time.time()
                    try:
                        pbar_mb = st.progress(0, text="Initializing PeakSig Engine & Global Background...")
                        db_p = db_config[sel_db_mb]["path"]

                        m_df = load_database_mapping(db_config[sel_db_mb]["map"])
                        if m_df.index.name == 'track_id':
                            m_df = m_df.reset_index()

                        assigned_peaks = proto_df[proto_df["cluster"] != 0]
                        q_total_global = len(assigned_peaks)
                        bed_strings_global = assigned_peaks['peak_id'].str.replace(':', '\t', regex=False).str.replace('-', '\t', regex=False) + '\n'
                        bed_bytes_global = ''.join(bed_strings_global).encode('utf-8')

                        res_global = run_peaksig(db_p, bed_bytes_global, pbar=None)
                        res_global.set_index('track_id', inplace=True)
                        global_overlaps = res_global['exact_overlap_query_peaks'].rename('global_overlap')

                        all_results = []

                        for i, p_id in enumerate(target_prototypes):
                            pbar_mb.progress(
                                int(((i + 0.5) / len(target_prototypes)) * 100),
                                text=f"Scoring Prototype {p_id} against {sel_db_mb}..."
                            )

                            sub_df = proto_df[proto_df['cluster'] == p_id]
                            q_total_proto = len(sub_df)

                            bed_strings = sub_df['peak_id'].str.replace(':', '\t', regex=False).str.replace('-', '\t', regex=False) + '\n'
                            bed_bytes = ''.join(bed_strings).encode('utf-8')

                            res_proto = run_peaksig(db_p, bed_bytes, pbar=None)
                            res_proto.set_index('track_id', inplace=True)

                            df_math = res_proto[[
                                'track_name', 'track_bins_total',
                                'exact_overlap_query_peaks', 'giggle_score'
                            ]].join(global_overlaps, how='inner')
                            df_math = df_math[df_math['track_bins_total'] >= min_db_peaks_mb].copy()
                            df_math = df_math[df_math['exact_overlap_query_peaks'] >= min_overlap].copy()

                            if df_math.empty:
                                continue

                            obs_fg = df_math['exact_overlap_query_peaks'].fillna(0).to_numpy().astype(float)
                            unshared_fg = np.maximum(0, q_total_proto - obs_fg)
                            obs_bg = np.maximum(0, df_math['global_overlap'].fillna(0).to_numpy().astype(float) - obs_fg)
                            unshared_bg = np.maximum(0, (q_total_global - q_total_proto) - obs_bg)

                            OR = (obs_fg * unshared_bg) / ((unshared_fg * obs_bg) + 1e-5)
                            df_math['OR'] = OR
                            df_math['Log2OR'] = np.log2(df_math['OR'].replace(0, 0.001))

                            n_total = obs_fg + unshared_fg + obs_bg + unshared_bg
                            exp_1 = ((obs_fg + unshared_fg) * (obs_fg + obs_bg)) / n_total
                            exp_2 = ((obs_fg + unshared_fg) * (unshared_fg + unshared_bg)) / n_total
                            exp_3 = ((obs_bg + unshared_bg) * (obs_fg + obs_bg)) / n_total
                            exp_4 = ((obs_bg + unshared_bg) * (unshared_fg + unshared_bg)) / n_total

                            chi2_stat = (np.abs(obs_fg - exp_1) - 0.5) ** 2 / exp_1 + \
                                        (np.abs(unshared_fg - exp_2) - 0.5) ** 2 / exp_2 + \
                                        (np.abs(obs_bg - exp_3) - 0.5) ** 2 / exp_3 + \
                                        (np.abs(unshared_bg - exp_4) - 0.5) ** 2 / exp_4

                            df_math['Pval'] = chi2.sf(chi2_stat, df=1)
                            df_math = add_fdr_qvalues(df_math, pval_col='Pval')
                            df_math['MinusLog10Pval'] = -np.log10(df_math['Pval'].replace(0, 1e-300))

                            df_math = df_math.reset_index()
                            df_math = merge_track_metadata(df_math, m_df)

                            if 'track_name_x' in df_math.columns:
                                df_math = df_math.rename(columns={'track_name_x': 'track_name'})
                                df_math = df_math.drop(columns=['track_name_y'], errors='ignore')
                            elif 'track_name' not in df_math.columns:
                                df_math['track_name'] = df_math['track_id'].astype(str)

                            df_math['Cluster'] = f"Prototype {p_id}"
                            df_math['Cluster_ID'] = p_id
                            df_math['Overlap_Ratio'] = df_math['exact_overlap_query_peaks'] / q_total_proto

                            all_results.append(df_math)

                        pbar_mb.progress(100, text="Finalizing results...")
                        pbar_mb.empty()

                        if all_results:
                            final_res = pd.concat(all_results, ignore_index=True)
                            final_res = build_enrichment_output(
                                final_res,
                                metadata=m_df,
                                reference_database=sel_db_mb,
                            )
                            st.session_state['mb_enrich_res'] = final_res
                            st.session_state['mb_active_enrich_db'] = sel_db_mb
                            st.session_state['mb_step3_done'] = True
                            st.session_state['download_archive']["tab3"]["table"] = final_res.copy()

                            candidate_cols = [c for c in final_res.columns if
                                              c.lower() in ['factor', 'cell_type', 'cell_line', 'tissue', 'ontology']]
                            for c in candidate_cols:
                                final_res[c] = final_res[c].replace(
                                    to_replace=r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True)

                            col_map = {c.lower(): c for c in final_res.columns}
                            if 'factor' in col_map and not final_res[col_map['factor']].isna().all():
                                p_label = col_map['factor']
                            elif 'cell_type' in col_map and not final_res[col_map['cell_type']].isna().all():
                                p_label = col_map['cell_type']
                            elif 'track_name' in col_map and not final_res[col_map['track_name']].isna().all():
                                p_label = col_map['track_name']
                            else:
                                p_label = 'track_id'

                            final_res['Display_Label'] = final_res[p_label].fillna(final_res['track_id'].astype(str))

                            agg_summary = final_res.groupby(['Display_Label', 'Cluster_ID']).agg({
                                'Log2OR': 'median',
                                'giggle_score': 'median',
                                'MinusLog10Pval': 'max',
                                'track_id': 'count'
                            }).reset_index()

                            valid_labels = agg_summary.groupby('Display_Label')['track_id'].sum()
                            valid_labels = valid_labels[valid_labels >= int(min_samp_mb)].index
                            agg_filtered = agg_summary[agg_summary['Display_Label'].isin(valid_labels)]

                            st.session_state['mb_cached_pivot_log2or'] = agg_filtered.pivot(index='Display_Label',
                                                                                            columns='Cluster_ID',
                                                                                            values='Log2OR').fillna(0)
                            st.session_state['mb_cached_pivot_giggle'] = agg_filtered.pivot(index='Display_Label',
                                                                                            columns='Cluster_ID',
                                                                                            values='giggle_score').fillna(0)
                            st.session_state['mb_cached_pivot_pval'] = agg_filtered.pivot(index='Display_Label',
                                                                                          columns='Cluster_ID',
                                                                                          values='MinusLog10Pval').fillna(0)
                            st.session_state['mb_cached_plot_label'] = p_label

                            st.session_state['mb_active_sort_col'] = "Global"
                            st.session_state['mb_active_sort_asc'] = False

                        else:
                            st.warning("⚠️ No tracks met the minimum overlap threshold for the selected prototypes.")

                    except Exception as e:
                        st.error(f"🚨 Enrichment Error: {e}")
                        import traceback
                        st.code(traceback.format_exc())

            # =================================================================
            # RENDER ENRICHMENT RESULTS (GLOBAL MAP + SUBTABS)
            # =================================================================
            if st.session_state.get('mb_step3_done') and st.session_state.get('mb_enrich_res') is not None:
                full_enrichment_results_mb = st.session_state['mb_enrich_res'].copy()
                res_df = full_enrichment_results_mb.copy()
                is_single_track_db_mb = is_single_observation_reference(
                    st.session_state.get('mb_active_enrich_db', sel_db_mb)
                )
                st.markdown("#### Refine factor and sample annotations")
                (res_df, plot_label, enrichment_group_selection_mb, top_groups_mb,
                 min_box_samples_mb, primary_enrich_metric_mb, metric_column) = render_cluster_enrichment_refinement(
                    res_df, grouping_key="mb_step3_detail", boxplot_key="mb_boxplot",
                    top_groups_key="mb_step3_top_groups_v2", metric_key="mb_primary_metric_choice",
                    default_label=st.session_state.get('mb_cached_plot_label', 'track_name'),
                    database_name=st.session_state.get('mb_active_enrich_db', sel_db_mb),
                )

                # Rebuild every overview matrix from the filtered tracks. This keeps
                # the heatmaps, rankings, downloads, and prototype boxplots in sync
                # with the selected factor and organ/tissue annotation.
                if not res_df.empty:
                    res_df['Display_Label'] = res_df[plot_label].fillna(
                        res_df.get('track_name', res_df['track_id']).astype(str)
                    )
                    filtered_summary = res_df.groupby(['Display_Label', 'Cluster_ID']).agg({
                        'Log2OR': 'median',
                        'giggle_score': 'median',
                        'MinusLog10Pval': 'max',
                        'track_id': 'count',
                    }).reset_index()
                    valid_labels = filtered_summary.groupby('Display_Label')['track_id'].sum()
                    valid_labels = valid_labels[valid_labels >= min_samp_mb].index
                    filtered_summary = filtered_summary[filtered_summary['Display_Label'].isin(valid_labels)]

                    st.session_state['mb_cached_pivot_log2or'] = filtered_summary.pivot(
                        index='Display_Label', columns='Cluster_ID', values='Log2OR'
                    ).fillna(0)
                    st.session_state['mb_cached_pivot_giggle'] = filtered_summary.pivot(
                        index='Display_Label', columns='Cluster_ID', values='giggle_score'
                    ).fillna(0)
                    st.session_state['mb_cached_pivot_pval'] = filtered_summary.pivot(
                        index='Display_Label', columns='Cluster_ID', values='MinusLog10Pval'
                    ).fillna(0)
                    st.session_state['mb_cached_plot_label'] = plot_label
                else:
                    st.session_state['mb_cached_pivot_log2or'] = pd.DataFrame()
                    st.session_state['mb_cached_pivot_giggle'] = pd.DataFrame()
                    st.session_state['mb_cached_pivot_pval'] = pd.DataFrame()
                    st.session_state['mb_cached_plot_label'] = plot_label

                enriched_cluster_ids = sorted(res_df['Cluster_ID'].unique())
                tab_names = [f"Prototype {cid}" for cid in enriched_cluster_ids] + ["🌐 All Prototypes Overview"]
                enrich_tabs = st.tabs(tab_names)

                # Keep the overview last so Prototype 1 is the initial result view.
                with enrich_tabs[len(enriched_cluster_ids)]:
                    if ('mb_cached_pivot_log2or' in st.session_state and
                            not st.session_state['mb_cached_pivot_log2or'].empty):
                        cluster_prefix = "Prototype"
                        sort_key = "mb_active_sort_col"
                        asc_key = "mb_active_sort_asc"

                        if sort_key not in st.session_state:
                            st.session_state[sort_key] = "Global"
                        if asc_key not in st.session_state:
                            st.session_state[asc_key] = False

                        pivoted_log2or = st.session_state['mb_cached_pivot_log2or']
                        pivoted_giggle = st.session_state['mb_cached_pivot_giggle']
                        pivoted_pval = st.session_state['mb_cached_pivot_pval']
                        plot_label = st.session_state.get('mb_cached_plot_label', plot_label)

                        view_layout = st.radio(
                            "Heatmap Display Layout",
                            options=["Side-by-Side (Log2OR & GIGGLE)", "Log2(Odds Ratio) Only", "GIGGLE Score Only"],
                            horizontal=True,
                            key="mb_view_layout_choice",
                            help="Show both enrichment metrics side by side or focus on one metric.",
                        )

                        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.5, 1.5, 2])
                        feature_count = len(pivoted_log2or)
                        if feature_count == 1:
                            max_features_to_show = 1
                            col_ctrl1.caption("Displaying the one matching factor/group.")
                        else:
                            max_features_to_show = col_ctrl1.slider(
                                "Number of Factors to Display",
                                min_value=1, max_value=min(150, feature_count),
                                value=min(40, feature_count), step=1 if feature_count < 15 else 5,
                                key="mb_num_factors_slider",
                                help="Limit the overview heatmap to the strongest-ranked factors.",
                            )

                        auto_or = float(
                            np.percentile(np.abs(pivoted_log2or.values[pivoted_log2or.values != 0]), 90)) if np.any(
                            pivoted_log2or.values != 0) else 1.5
                        sat_limit_or = col_ctrl2.slider(
                            "Log2OR Saturation (± Limit)",
                            min_value=0.5, max_value=4.0,
                            value=max(0.8, min(2.5, round(auto_or, 1))), step=0.1,
                            key="mb_sat_or_slider",
                            help="Clamps Log2OR color extremes so subtle enrichments pop."
                        )

                        stable_top = pivoted_log2or.abs().max(axis=1).sort_values(ascending=False).head(max_features_to_show).index
                        sub_log2or = pivoted_log2or.loc[stable_top]
                        sub_giggle = pivoted_giggle.loc[stable_top]
                        sub_pval = pivoted_pval.loc[stable_top]

                        active_sort = st.session_state[sort_key]
                        is_asc = st.session_state[asc_key]

                        if active_sort != "Global" and active_sort in sub_log2or.columns:
                            target_metric = sub_log2or[active_sort] if "GIGGLE" not in view_layout else sub_giggle[active_sort]
                            ordered_factors = target_metric.sort_values(ascending=is_asc).index
                            status_text = f"Sorted by **Prototype {active_sort}** ({'Ascending ▲' if is_asc else 'Descending ▼'})"
                        else:
                            ordered_factors = sub_log2or.max(axis=1).sort_values(ascending=is_asc).index
                            status_text = f"Sorted by **Global Maximum** ({'Ascending ▲' if is_asc else 'Descending ▼'})"

                        col_ctrl3.markdown(f"<div style='padding-top:25px;'>{status_text}</div>", unsafe_allow_html=True)

                        st.markdown("**Click a column header to re-sort rows across all panels:**")
                        header_cols = st.columns([1.5] + [1.0] * len(enriched_cluster_ids))

                        if header_cols[0].button("🌐 Global", key="mb_btn_sort_global", width="stretch"):
                            if st.session_state[sort_key] == "Global":
                                st.session_state[asc_key] = not st.session_state[asc_key]
                            else:
                                st.session_state[sort_key] = "Global"
                                st.session_state[asc_key] = False
                            st.rerun()

                        for idx, cid in enumerate(enriched_cluster_ids, start=1):
                            arrow = "▲" if (st.session_state[sort_key] == cid and is_asc) else (
                                "▼" if st.session_state[sort_key] == cid else "⇅")
                            if header_cols[idx].button(f"P{cid} {arrow}", key=f"mb_btn_sort_{cid}", width="stretch"):
                                if st.session_state[sort_key] == cid:
                                    st.session_state[asc_key] = not st.session_state[asc_key]
                                else:
                                    st.session_state[sort_key] = cid
                                    st.session_state[asc_key] = False
                                st.rerun()

                        vals_or = sub_log2or.loc[ordered_factors]
                        vals_giggle = sub_giggle.loc[ordered_factors]
                        vals_pval = sub_pval.loc[ordered_factors]

                        vals_giggle_raw = vals_giggle.clip(lower=0)
                        giggle_color_matrix = pd.DataFrame(index=vals_giggle_raw.index, columns=vals_giggle_raw.columns)

                        for col in vals_giggle_raw.columns:
                            col_vals = vals_giggle_raw[col].values
                            non_zero = col_vals[col_vals > 0]
                            if len(non_zero) > 0:
                                p95 = float(np.percentile(non_zero, 95))
                                cap_val = max(10.0, p95)
                                giggle_color_matrix[col] = np.clip(col_vals / cap_val, 0.0, 1.0)
                            else:
                                giggle_color_matrix[col] = 0.0

                        show_cell_text = len(ordered_factors) <= 50
                        if show_cell_text:
                            formatted_flat = np.array([f"{v:,.0f}" if v >= 1.0 else "" for v in vals_giggle_raw.values.flatten()])
                            cell_text_giggle = formatted_flat.reshape(vals_giggle_raw.shape)
                        else:
                            cell_text_giggle = None

                        chart_height = max(450, (len(ordered_factors) * 22) + 120)
                        col_labels = [f"Prototype {c}" for c in vals_or.columns]

                        custom_hover = np.empty(vals_or.shape, dtype=object)
                        custom_hover_giggle = np.empty(vals_giggle_raw.shape, dtype=object)

                        for r_i in range(vals_or.shape[0]):
                            for c_i in range(vals_or.shape[1]):
                                f_name = ordered_factors[r_i]
                                c_name = vals_or.columns[c_i]
                                or_v = vals_or.values[r_i, c_i]
                                gig_v = vals_giggle_raw.values[r_i, c_i]
                                pv_v = vals_pval.values[r_i, c_i]

                                custom_hover[r_i, c_i] = (
                                    f"<b>Factor:</b> {f_name}<br>"
                                    f"<b>Prototype:</b> {c_name}<br>"
                                    f"<b>Log2OR:</b> {or_v:.3f}<br>"
                                    f"<b>GIGGLE Score:</b> {gig_v:,.1f}<br>"
                                    f"<b>-Log10(P-val):</b> {pv_v:.2f}"
                                )
                                custom_hover_giggle[r_i, c_i] = (
                                    f"<b>Factor:</b> {f_name}<br>"
                                    f"<b>Prototype:</b> {c_name}<br>"
                                    f"<b>Raw GIGGLE Score:</b> {gig_v:,.1f}<br>"
                                    f"<b>Log2OR:</b> {or_v:.3f}<br>"
                                    f"<b>-Log10(P-val):</b> {pv_v:.2f}"
                                )

                        if view_layout == "Side-by-Side (Log2OR & GIGGLE)":
                            fig_overview = make_subplots(
                                rows=1, cols=2,
                                shared_yaxes=True,
                                horizontal_spacing=0.08,
                                subplot_titles=[
                                    "<b>Log2(Odds Ratio)</b> [Effect Size]",
                                    "<b>Raw GIGGLE Score</b> [Per-Column Normalized]"
                                ]
                            )

                            fig_overview.add_trace(go.Heatmap(
                                z=vals_or.values,
                                x=col_labels,
                                y=vals_or.index,
                                colorscale='RdBu_r',
                                zmid=0,
                                zmin=-sat_limit_or,
                                zmax=sat_limit_or,
                                customdata=custom_hover,
                                coloraxis="coloraxis1",
                                hovertemplate="%{customdata}<extra></extra>"
                            ), row=1, col=1)

                            fig_overview.add_trace(go.Heatmap(
                                z=giggle_color_matrix.values.astype(float),
                                x=col_labels,
                                y=vals_giggle_raw.index,
                                colorscale='YlGnBu',
                                zmin=0.0,
                                zmax=1.0,
                                text=cell_text_giggle,
                                texttemplate="%{text}" if show_cell_text else None,
                                textfont=dict(size=9),
                                customdata=custom_hover_giggle,
                                coloraxis="coloraxis2",
                                hovertemplate="%{customdata}<extra></extra>"
                            ), row=1, col=2)

                            fig_overview.update_layout(
                                template="plotly_white",
                                height=chart_height,
                                margin=dict(l=170, t=100, b=40, r=80),
                                coloraxis1=dict(
                                    colorscale='RdBu_r', cmid=0, cmin=-sat_limit_or, cmax=sat_limit_or,
                                    colorbar=dict(
                                        title=dict(text="Log2(OR)", side="top", font=dict(size=10)),
                                        len=0.45, y=0.5, x=0.46, thickness=12,
                                        outlinewidth=1, outlinecolor="#E2E8F0"
                                    )
                                ),
                                coloraxis2=dict(
                                    colorscale='YlGnBu', cmin=0.0, cmax=1.0,
                                    colorbar=dict(
                                        title=dict(text="GIGGLE Relative<br>(Column Scaled)", side="top", font=dict(size=10)),
                                        tickvals=[0.0, 0.5, 1.0],
                                        ticktext=["0", "Mid", "Top (≥p95)"],
                                        len=0.45, y=0.5, x=1.02, thickness=12,
                                        outlinewidth=1, outlinecolor="#E2E8F0"
                                    )
                                )
                            )
                            fig_overview.update_xaxes(
                                side='top', tickangle=-45,
                                showticklabels=len(vals_or.columns) <= 25,
                            )
                            fig_overview.update_yaxes(autorange='reversed')

                        else:
                            is_or = "Log2" in view_layout
                            fig_overview = go.Figure(data=go.Heatmap(
                                z=vals_or.values if is_or else giggle_color_matrix.values.astype(float),
                                x=col_labels,
                                y=vals_or.index,
                                colorscale='RdBu_r' if is_or else 'YlGnBu',
                                zmid=0 if is_or else None,
                                zmin=-sat_limit_or if is_or else 0.0,
                                zmax=sat_limit_or if is_or else 1.0,
                                text=None if is_or else cell_text_giggle,
                                texttemplate="%{text}" if (not is_or and show_cell_text) else None,
                                textfont=dict(size=9),
                                customdata=custom_hover if is_or else custom_hover_giggle,
                                colorbar=dict(
                                    title=dict(text="Log2(OR)" if is_or else "GIGGLE Relative<br>(Column Scaled)", side="top"),
                                    tickvals=[-sat_limit_or, 0, sat_limit_or] if is_or else [0.0, 0.5, 1.0],
                                    ticktext=[f"-{sat_limit_or:.1f}", "0", f"+{sat_limit_or:.1f}"] if is_or else ["0", "Mid", "Top (≥p95)"],
                                    lenmode="pixels", len=160, thickness=14, yanchor="top", y=1.0, x=1.02
                                ),
                                hovertemplate="%{customdata}<extra></extra>"
                            ))
                            fig_overview.update_layout(
                                title=dict(text=f"Epigenetic Driver Overview — {'Log2(Odds Ratio)' if is_or else 'GIGGLE Scores'}", font=dict(size=13)),
                                xaxis={
                                    'side': 'top', 'tickangle': -45,
                                    'showticklabels': len(vals_or.columns) <= 25,
                                },
                                yaxis={'autorange': 'reversed'},
                                height=chart_height,
                                margin=dict(l=170, t=100, b=40, r=100),
                                template="plotly_white"
                            )

                        with st.container(height=1000):
                            render_adaptive_heatmap(
                                fig_overview,
                                key="mb_global_enrich_plot",
                            )

                        # --- OVERVIEW DOWNLOADS: SVG & TABLES ---
                        overview_figure_col, overview_csv_col = st.columns(2)
                        render_plotly_figure_downloads(
                            fig_overview,
                            file_stem="PeakSig_Overview_Drivers",
                            key_prefix="mb_overview_drivers",
                            width=1400,
                            height=chart_height + 100,
                            container=overview_figure_col,
                        )
                        overview_csv_col.download_button(
                            label="📋 Download Overview Pivot (.CSV)",
                            data=vals_or.to_csv().encode('utf-8'),
                            file_name="PeakSig_Overview_Log2OR.csv",
                            mime="text/csv",
                            key="mb_dl_overview_csv"
                        )

                    else:
                        st.warning(f"⚠️ No features passed the minimum threshold of {min_samp_mb} tracks per label.")

                # --- SUBTABS 1..N: INDIVIDUAL PROTOTYPE PROFILES ---
                plot_label = st.session_state.get('mb_cached_plot_label', plot_label)
                for tab_idx, cid in enumerate(enriched_cluster_ids):
                    with enrich_tabs[tab_idx]:
                        c_data = res_df[res_df['Cluster_ID'] == cid].copy()
                        # Do not discard groups or observations before constructing
                        # boxplots. The Top Factors/Groups control limits categories
                        # only; every track in each displayed category is retained.
                        df_source = c_data.copy()
                        if not is_single_track_db_mb:
                            group_sizes = df_source.groupby(plot_label, observed=True)["track_id"].transform("size")
                            df_source = df_source[group_sizes >= min_box_samples_mb].copy()

                        if df_source.empty:
                            st.warning(
                                f"⚠️ No rows for Prototype {cid} have at least "
                                f"{min_box_samples_mb} samples."
                            )
                        else:
                            # 2. Rank factors by the selected metric (GIGGLE or Log2OR) and cap to top 25
                            ord_c = (
                                df_source.groupby(plot_label)[metric_column]
                                .median()
                                .sort_values(ascending=False)
                                .head(int(top_groups_mb))
                                .index
                            )
                            df_plot_c = df_source[df_source[plot_label].isin(ord_c)].copy()

                            st.subheader(f"🌐 Prototype {cid}: Driver Profile ({plot_label.capitalize()})")

                            max_tracks_per_group = df_plot_c.groupby(plot_label)['track_id'].count().max()
                            is_agg = max_tracks_per_group > 1 and not is_single_track_db_mb

                            h_data = ['exact_overlap_query_peaks', 'Pval', 'FDR_qval', 'track_name', 'Log2OR', 'MinusLog10Pval']
                            for c in ['Ontology', 'Tissue', 'Factor', 'Cell_Type', 'Cell_line', 'broad_organ']:
                                if c in df_plot_c.columns and c != plot_label and c not in h_data:
                                    h_data.append(c)

                            chart_height = categorical_plot_height(len(ord_c), has_legend=bool(is_agg))

                            if is_agg:
                                fig_c = px.box(
                                    df_plot_c,
                                    x=metric_column,
                                    y=plot_label,
                                    color=plot_label,
                                    category_orders={plot_label: list(ord_c)},
                                    hover_data=h_data,
                                    template='simple_white',
                                    height=chart_height,
                                    points=False,
                                    color_discrete_sequence=px.colors.qualitative.Plotly
                                )
                                fig_c = add_bordered_boxplot_points(
                                    fig_c,
                                    df_plot_c,
                                    x=metric_column,
                                    y=plot_label,
                                    category_order=list(ord_c),
                                    force_bar=is_single_track_db_mb,
                                    settings_key_prefix="mb_boxplot",
                                )
                            else:
                                fig_c = px.bar(
                                    df_plot_c,
                                    x=metric_column,
                                    y=plot_label,
                                    color=plot_label,
                                    category_orders={plot_label: list(ord_c)},
                                    hover_data=h_data,
                                    orientation='h',
                                    template='simple_white',
                                    height=chart_height,
                                    color_discrete_sequence=px.colors.qualitative.Plotly
                                )
                                for trace in fig_c.data:
                                    trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                    trace.marker.line.width = 1

                            if metric_column == "Log2OR":
                                fig_c.add_vline(x=0, line_dash="dash", line_color="red", line_width=2)

                            fig_c.update_layout(
                                showlegend=bool(is_agg),
                                bargap=0.45,
                                violingap=0.45,
                                yaxis={'autorange': True, 'showgrid': False, 'showline': False},
                                xaxis={
                                    'side': 'top',
                                    'showgrid': True,
                                    'gridwidth': 1,
                                    'gridcolor': "rgba(200, 200, 200, 0.4)",
                                    'showline': False,
                                    'zeroline': False,
                                    'title': fig_c.layout.xaxis.title.text if is_agg else primary_enrich_metric_mb
                                },
                                font=dict(size=18),
                                margin=dict(l=150, t=80, b=20, r=20)
                            )
                            fig_c.update_xaxes(tickfont=dict(size=17), title_font=dict(size=19))
                            fig_c.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))

                            for i in range(len(ord_c) - 1):
                                fig_c.add_hline(y=i + 0.5, line_width=1, line_color="rgba(128, 128, 128, 0.08)", layer="below")
                            for i in range(0, len(ord_c), 2):
                                fig_c.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.03)", layer="below", line_width=0)

                            render_responsive_plotly_chart(
                                fig_c, key=f"mb_proto_{cid}_plot_t1", viewport_fraction=0.5
                            )

                            # --- INDIVIDUAL PROTOTYPE DOWNLOADS: SVG & TABLES ---
                            figure_col_p, col_p_dl2, col_p_dl3 = st.columns(3)
                            render_plotly_figure_downloads(
                                fig_c,
                                file_stem=f"PeakSig_Prototype_{cid}_Profile",
                                key_prefix=f"mb_proto_{cid}_profile",
                                width=1200,
                                height=chart_height + 80,
                                container=figure_col_p,
                            )
                            col_p_dl2.download_button(
                                label=f"📋 Download Prototype {cid} Factors (.CSV)",
                                data=build_enrichment_output(
                                    df_plot_c,
                                    reference_database=st.session_state.get('mb_active_enrich_db', sel_db_mb),
                                ).to_csv(index=False).encode('utf-8'),
                                file_name=f"PeakSig_Prototype_{cid}_Factors.csv",
                                mime="text/csv",
                                key=f"mb_dl_proto_{cid}_csv"
                            )
                            combined_download = res_df.copy()
                            combined_download.insert(
                                0, "Input_or_Group",
                                combined_download['Cluster_ID'].map(lambda value: f"Prototype {value}"),
                            )
                            combined_download = build_enrichment_output(
                                combined_download,
                                reference_database=st.session_state.get('mb_active_enrich_db', sel_db_mb),
                            )
                            col_p_dl3.download_button(
                                "📥 Download all prototype tables",
                                combined_download.to_csv(index=False).encode("utf-8"),
                                "PeakSig_All_Prototype_Tables.csv",
                                "text/csv",
                                key=f"mb_dl_all_tables_{cid}",
                                width="stretch",
                            )

                # This workflow-level step deliberately sits outside the enrichment
                # tabs so it remains visible for the overview and every prototype.
                focused_clusters_mb = st.session_state.get("mb_cluster_df")
                focused_source_mb = st.session_state.get("mb_display_matrix")
                if (
                    focused_clusters_mb is not None
                    and "peak_id" in focused_clusters_mb.columns
                    and focused_source_mb is not None
                ):
                    render_cluster_focused_validation(
                        step_title="Step 4",
                        key_prefix="mb_focused",
                        cluster_df=focused_clusters_mb,
                        source_matrix=focused_source_mb,
                        enrichment_results=full_enrichment_results_mb,
                        active_database=st.session_state.get("mb_active_enrich_db", sel_db_mb),
                        metric_column=metric_column,
                        cluster_label="Prototype",
                        sample_metadata=st.session_state.get("mb_custom_metadata"),
                        source_column_groups=st.session_state.get("mb_display_groups"),
                        continuous_source=False,
                        enrichment_group_filter=enrichment_group_selection_mb,
                        column_label_font_size=PATTERN_HEATMAP_COLUMN_FONT_SIZE,
                        tilesig_row_limit=PATTERN_TILESIG_ROW_LIMIT,
                    )
                elif focused_clusters_mb is not None:
                    st.info(
                        "Re-run Step 2 once to save the displayed peak subset and "
                        "sample ordering for focused validation."
                    )

                # Final page section: retain only the complete track-level table.
                st.divider()
                st.markdown("#### 📋 Consolidated Multi-Prototype Results")
                sorted_df = res_df.sort_values(
                    by=['Cluster_ID', 'Log2OR'], ascending=[True, False]
                )
                complete_export = build_enrichment_output(
                    sorted_df,
                    reference_database=st.session_state.get('mb_active_enrich_db', sel_db_mb),
                )
                display_table = build_enrichment_display_table(
                    complete_export,
                    grouping_column="Cluster",
                    grouping_label="Prototype",
                )
                _, consolidated_download_col = st.columns([3, 1])
                consolidated_download_col.download_button(
                    label="📥 Download Full Detailed Records (.CSV)",
                    data=complete_export.to_csv(index=False).encode('utf-8'),
                    file_name="PeakSig_All_Track_Records.csv",
                    mime="text/csv",
                    key="mb_dl_all_records_csv",
                    width="stretch",
                )
                st.dataframe(
                    display_table.head(1000).style.format(
                        enrichment_display_formatters(display_table),
                        na_rep="-",
                    ),
                    width="stretch",
                    hide_index=True,
                )
