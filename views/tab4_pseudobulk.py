# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import io
import time
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import chi2
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors
import plotly.express as px
from peaksig.ui_grouping import (
    add_bordered_boxplot_points,
    categorical_plot_height,
    is_single_observation_reference,
    render_factor_grouping_controls,
    render_responsive_plotly_chart,
)
from peaksig.clustering import finite_correlation_sample_order
from peaksig.heatmap_rendering import render_adaptive_heatmap
from peaksig.heatmap_display import add_row_group_gaps, top_annotation_colors
from peaksig.ui_shell import (
    persistent_file_uploader,
    render_boxplot_controls,
    render_minimum_boxplot_samples,
    render_reference_filters,
    render_sample_display_options,
    render_plotly_figure_downloads,
    render_runtime_notice,
)
from peaksig.example_workflows import (
    activate_example,
    render_example_banner,
    render_example_download,
)
from views.focused_validation import render_cluster_focused_validation

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

from config import db_config
from peaksig.ui_databases import render_database_selector
from utils import (
    build_enrichment_output,
    build_enrichment_display_table,
    find_elbow_cutoff_py,
    parse_sample_metadata,
    format_sample_id,
    run_peaksig,
    add_fdr_qvalues,
    load_database_mapping,
    merge_track_metadata,
    enrichment_display_formatters,
)


def choose_cutoff_py(values: np.ndarray, method: str = "percentile", fixed_val: float = None,
                     percentile: float = 0.20) -> float:
    finite_vals = values[np.isfinite(values)]
    if len(finite_vals) == 0:
        return 0.0
    if method == "fixed":
        return float(fixed_val) if fixed_val is not None else float(np.median(finite_vals))
    elif method == "percentile":
        return float(np.quantile(finite_vals, percentile))
    elif method == "elbow":
        return find_elbow_cutoff_py(finite_vals, increasing=True)
    return float(np.quantile(finite_vals, 0.20))


def plot_filter_distribution_plotly(values: np.ndarray, cutoff: float, title: str, xlab: str) -> go.Figure:
    finite_vals = values[np.isfinite(values)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=finite_vals,
        nbinsx=100,
        marker=dict(color="#2C3E50", line=dict(color="white", width=0.5)),
        opacity=0.85,
        name="Peaks"
    ))
    fig.add_vline(
        x=cutoff,
        line_dash="dash",
        line_color="#E74C3C",
        line_width=2,
        annotation_text=f"Cutoff: {cutoff:.3f}",
        annotation_position="top right"
    )
    fig.update_layout(
        title=dict(text=f"<b>{title}</b><br><sup>Applied Cutoff: {cutoff:.4f}</sup>",
                   font=dict(size=13, color="#111111")),
        xaxis_title=xlab,
        yaxis_title="Number of peaks",
        template="plotly_white",
        height=320,
        margin=dict(l=50, r=30, t=50, b=40),
        showlegend=False
    )
    return fig


# =========================================================================
# --- TAB 4: CONTINUOUS PSEUDOBULK REGULATORY DISCOVERY ---
# =========================================================================
def render_tab4(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🔬 [Pseudo]bulk Profiling")
            st.info(
                "Ingest continuous bulk or pseudobulk count/signal matrices, run dynamic signal/variance filtering, "
                "and cluster features across continuous intensity scales."
            )

        # ---------------------------------------------------------------------
        # STEP 1: INGEST SIGNAL MATRIX & METADATA CONFIGURATION
        # ---------------------------------------------------------------------
        step_title_col, example_col, download_col = st.columns(
            [3.4, 1, 1.15], vertical_alignment="center"
        )
        step_title_col.subheader("📥 Step 1: Ingest Signal Matrix & Sample Metadata")
        example_col.button(
            "🧪 Run example",
            key="pb_example_btn",
            width="stretch",
            on_click=activate_example,
            args=("pseudobulk_nsclc",),
            kwargs={
                "description_key": "pb_example_id",
                "upload_key": "pb_pure_cont_in",
                "state_values": {
                    "pb_infer_cohort_check": True,
                    "pb_label_mode_choice": "Full Name",
                    "pb_clustering_method": "Dynamic Tree Cut (DTC)",
                    "pb_sig_metric": "max",
                    "pb_sig_method": "Percentile",
                    "pb_sig_pct": 0.50,
                    "pb_var_metric": "sd",
                    "pb_var_method": "Percentile",
                    "pb_var_pct": 0.20,
                    "pb_min_samp": 1,
                    "pb_top_n_filt": 10000,
                    "pb_dtc_deepsplit": 0,
                    "pb_db_choice_context": "All",
                    "pb_db_choice_assay": "All",
                    "pb_db_choice": "Cistrome Tranfac",
                    "pb_focused_preferred_factors": ["TP63", "TP73", "TTF1", "FOXA1"],
                    "pb_step1_done": False,
                    "pb_step2_done": False,
                    "pb_step3_done": False,
                    "pb_step4_done": False,
                },
                "clear_keys": (
                    "pb_cont_mat",
                    "pb_filtered_mat",
                    "pb_cluster_df",
                    "pb_enrich_res",
                    "pb_cont_fig",
                ),
                "clear_prefixes": ("pb_step4_detail_", "pb_focused_"),
                "pending_keys": (
                    "pb_example_pending_load",
                    "pb_example_pending_filter",
                    "pb_example_pending_cluster",
                    "pb_example_pending_enrich",
                    "pb_focused_example_pending_build",
                ),
                "highlight_keys": (
                    "pb_pure_cont_in",
                    "pb_infer_cohort_check",
                    "pb_label_mode_choice",
                    "pb_clustering_method",
                    "pb_sig_metric",
                    "pb_sig_method",
                    "pb_sig_pct",
                    "pb_var_metric",
                    "pb_var_method",
                    "pb_var_pct",
                    "pb_min_samp",
                    "pb_top_n_filt",
                    "pb_dtc_deepsplit",
                    "pb_db_choice_context",
                    "pb_db_choice_assay",
                    "pb_db_choice",
                    "pb_focused_factors",
                ),
            },
        )
        with download_col:
            render_example_download("pseudobulk_nsclc")

        uploaded_file = persistent_file_uploader(
            "Upload Continuous Count/Signal Matrix (TSV, CSV, or .GZ)",
            type=["tsv", "csv", "txt", "gz"],
            key="pb_pure_cont_in"
        )

        annotation_col_pb, display_col_pb = st.columns(2, vertical_alignment="top")
        with annotation_col_pb:
            st.markdown("##### 📑 Optional: Sample Annotation & Metadata Table")
            meta_file = persistent_file_uploader(
                "Upload Annotation Table (CSV/TSV with Sample ID, Cohort/Group, Display Label)",
                type=["tsv", "csv", "txt"],
                key="pb_meta_upload",
                help="Row identifiers or first column must match your signal matrix column names."
            )
        with display_col_pb:
            st.markdown("##### 🏷️ Sample Display & Annotation Options")
            sample_display_host_pb = st.container()

        col_b1, col_b2, _ = st.columns([1, 1, 3])
        submit_load = col_b1.button(
            "📥 Load Matrix & Metadata", type="primary", key="pb_step1_load_matrix_btn"
        ) or st.session_state.pop("pb_example_pending_load", False)
        if col_b2.button("🗑️️ Reset", key="pb_reset_btn"):
            for k in ['pb_cont_mat', 'pb_custom_metadata', 'pb_cluster_df', 'pb_cont_fig',
                      'pb_variance_matrix', 'pb_display_matrix', 'pb_display_groups', 'pb_display_ceiling', 'pb_enrich_res',
                      'pb_step1_done', 'pb_step2_done', 'pb_step3_done', 'pb_step4_done']:
                st.session_state[k] = None if any(
                    token in k for token in ('mat', 'meta', 'df', 'fig', 'matrix', 'res', 'ceiling')
                ) else False
            for k in [key for key in st.session_state if key.startswith("pb_focused_")]:
                st.session_state.pop(k, None)
            st.session_state.pop("pb_example_id", None)
            st.session_state.pop("pb_example_pending_load", None)
            st.session_state.pop("pb_example_pending_filter", None)
            st.session_state.pop("pb_example_pending_cluster", None)
            st.session_state.pop("pb_example_pending_enrich", None)
            st.session_state.pop("pb_focused_example_pending_build", None)
            st.rerun()

        if submit_load:
            if not uploaded_file:
                st.warning("⚠️ Please select a matrix file to upload.")
            else:
                try:
                    sep = "," if uploaded_file.name.endswith((".csv", ".csv.gz")) else "\t"
                    df_raw = pd.read_csv(uploaded_file, sep=sep, index_col=0)
                    df_raw.index = df_raw.index.astype(str).str.strip()
                    df_raw.columns = df_raw.columns.astype(str).str.strip()

                    raw_vals = df_raw.values
                    finite_vals = raw_vals[np.isfinite(raw_vals)]
                    q99 = float(np.percentile(finite_vals, 99.9)) if len(finite_vals) > 0 else 0.0
                    min_val = float(np.nanmin(raw_vals)) if len(finite_vals) > 0 else 0.0
                    is_float = not np.issubdtype(df_raw.values.dtype, np.integer)

                    if min_val < 0 or (q99 <= 25.0 and is_float):
                        log2_df = df_raw.astype(float).copy()
                        st.info(
                            f"ℹ️ Pre-normalized / log-transformed values detected (99.9th percentile: {q99:.2f}, Min: {min_val:.2f}). Skipping CPM scaling.")
                    else:
                        lib_sizes = df_raw.sum(axis=0).replace(0, 1)
                        cpm = df_raw.div(lib_sizes, axis=1) * 1e6
                        log2_df = np.log2(cpm + 1.0)
                        st.success(
                            f"✅ Library size scaled to Log2(CPM + 1) across **{df_raw.shape[0]:,} peaks** and **{df_raw.shape[1]} samples**.")

                    st.session_state['pb_cont_mat'] = log2_df

                    if meta_file is not None:
                        try:
                            m_sep = "," if meta_file.name.endswith(".csv") else "\t"
                            raw_meta = pd.read_csv(meta_file, sep=m_sep)
                            raw_meta.columns = [str(c).strip() for c in raw_meta.columns]
                            st.session_state['pb_raw_meta_df'] = raw_meta
                        except Exception as em:
                            st.warning(f"⚠️ Could not parse annotation table: {em}")
                            st.session_state['pb_raw_meta_df'] = None
                    else:
                        st.session_state['pb_raw_meta_df'] = None

                    st.session_state['pb_step1_done'] = True
                    st.session_state['pb_step2_done'] = False
                    st.session_state['pb_step3_done'] = False
                    st.session_state['pb_step4_done'] = False
                except Exception as e:
                    st.error(f"Ingestion error: {e}")

        # ---------------------------------------------------------------------
        # SAMPLE NAMING & COHORT ANNOTATION CONTROLS
        # ---------------------------------------------------------------------
        if not st.session_state.get('pb_step1_done'):
            render_runtime_notice()

        if st.session_state.get('pb_step1_done') and st.session_state.get('pb_cont_mat') is not None:
            mat_cols = list(st.session_state['pb_cont_mat'].columns)
            raw_meta = st.session_state.get('pb_raw_meta_df')

            if raw_meta is not None:
                sample_display_host_pb.info(
                    "💡 **Metadata file detected.** Configure column associations below:"
                )
                id_col = sample_display_host_pb.selectbox(
                    "Sample ID Column (Matches Matrix Columns)",
                    options=list(raw_meta.columns),
                    index=0,
                    key="pb_id_col_choice",
                    help="Select the metadata column whose values match the matrix sample names.",
                )

                remaining_cols = [c for c in raw_meta.columns if c != id_col]
                col_m2, col_m3 = sample_display_host_pb.columns(2)
                group_col = col_m2.selectbox("Cohort / Group (Top Bar)",
                                             options=["None (All Samples)"] + remaining_cols,
                                             index=1 if remaining_cols else 0, key="pb_grp_col_choice",
                                             help="Select the metadata field used for the heatmap's top annotation colors.")
                label_col = col_m3.selectbox("Display Label (X-axis)",
                                             options=["Sample ID (Keep Matrix ID)"] + remaining_cols, index=0,
                                             key="pb_lbl_col_choice",
                                             help="Select the metadata field used to label displayed sample columns.")

                m_lookup = raw_meta.copy()
                m_lookup[id_col] = m_lookup[id_col].astype(str).str.strip()
                m_lookup.set_index(id_col, inplace=True)

                parsed_meta_df = pd.DataFrame(index=m_lookup.index)
                parsed_meta_df['Group'] = m_lookup[group_col].astype(
                    str) if group_col != "None (All Samples)" else "All Samples"
                parsed_meta_df['Display_Label'] = m_lookup[label_col].astype(
                    str) if label_col != "Sample ID (Keep Matrix ID)" else m_lookup.index.astype(str)
                st.session_state['pb_custom_metadata'] = parsed_meta_df

            else:
                st.session_state['pb_custom_metadata'] = None
                render_sample_display_options(
                    key_prefix="pb",
                    container=sample_display_host_pb,
                    sample_names=mat_cols,
                    infer_label="Infer Cohort / Group from Matrix Column Names",
                    infer_help=(
                        "Extract the first token from each matrix column name as the cohort/group. "
                        "The uploaded matrix filename is never used for sample inference."
                    ),
                )
        else:
            render_sample_display_options(
                key_prefix="pb",
                container=sample_display_host_pb,
                sample_names=["Sample_1"],
                infer_label="Infer Cohort / Group from Matrix Column Names",
                infer_help=(
                    "After loading, extract the first token from each matrix column name as the "
                    "cohort/group. The uploaded matrix filename is never used."
                ),
            )

        render_example_banner("pb_example_id")

        # ---------------------------------------------------------------------
        # STEP 2: DYNAMIC SIGNAL & VARIANCE FILTERING WITH QC PLOTS
        # ---------------------------------------------------------------------
        if st.session_state.get('pb_step1_done') and st.session_state.get('pb_cont_mat') is not None:
            mat = st.session_state['pb_cont_mat']
            st.divider()
            st.subheader("📈 Step 2: Dynamic Signal & Variance Filtering")

            col_qc1, col_qc2 = st.columns(2)

            with col_qc1:
                st.markdown("#### Low-Signal Filter")
                sig_metric = st.radio("Signal Metric", ["max", "mean"], horizontal=True, key="pb_sig_metric", help="Summarize each peak by its maximum or mean signal across samples.")
                sig_values = mat.max(axis=1).values if sig_metric == "max" else mat.mean(axis=1).values

                sig_method = st.selectbox("Cutoff Method", ["Percentile", "Elbow", "Fixed"], key="pb_sig_method", help="Choose how the minimum signal threshold is determined.")
                sig_pct = st.slider("Percentile", 0.05, 0.95, 0.50, 0.05,
                                    key="pb_sig_pct", help="Keep peaks above this percentile of the signal distribution.") if sig_method == "Percentile" else 0.50
                sig_fix = st.number_input("Fixed Cutoff", 0.0, float(mat.max().max()), 1.5, 0.1,
                                          key="pb_sig_fix", help="Enter the absolute signal threshold used to retain peaks.") if sig_method == "Fixed" else None

                sig_cutoff = choose_cutoff_py(sig_values, method=sig_method.lower(), fixed_val=sig_fix,
                                              percentile=sig_pct)
                fig_sig = plot_filter_distribution_plotly(sig_values, sig_cutoff, "Low-Signal Peak Filtering",
                                                          f"{sig_metric.capitalize()} Signal across samples")
                st.plotly_chart(fig_sig, use_container_width=True)

            with col_qc2:
                st.markdown("#### Low-Variance Filter")
                var_metric = st.radio("Variance Metric", ["sd", "var", "mad"], horizontal=True, key="pb_var_metric", help="Choose how variability across samples is measured for each peak.")
                if var_metric == "sd":
                    var_values = mat.std(axis=1).values
                elif var_metric == "var":
                    var_values = mat.var(axis=1).values
                else:
                    med = mat.median(axis=1)
                    var_values = mat.sub(med, axis=0).abs().median(axis=1).values

                var_method = st.selectbox("Cutoff Method", ["Percentile", "Elbow", "Fixed"], key="pb_var_method", help="Choose how the minimum variability threshold is determined.")
                var_pct = st.slider("Percentile", 0.05, 0.95, 0.20, 0.05,
                                    key="pb_var_pct", help="Keep peaks above this percentile of the variability distribution.") if var_method == "Percentile" else 0.20
                var_fix = st.number_input("Fixed Cutoff", 0.0, 5.0, 0.3, 0.05,
                                          key="pb_var_fix", help="Enter the absolute variability threshold used to retain peaks.") if var_method == "Fixed" else None

                var_cutoff = choose_cutoff_py(var_values, method=var_method.lower(), fixed_val=var_fix,
                                              percentile=var_pct)
                fig_var = plot_filter_distribution_plotly(var_values, var_cutoff, "Low-Variance Peak Filtering",
                                                          f"Row {var_metric.upper()}")
                st.plotly_chart(fig_var, use_container_width=True)

            col_f1, col_f2 = st.columns(2)
            min_samp_above = col_f1.number_input("Min Samples Above Signal Cutoff", 1, mat.shape[1], 1,
                                                 key="pb_min_samp", help="Require each retained peak to exceed the signal cutoff in at least this many samples.")
            max_variable_peaks = min(25000, len(mat))
            min_variable_peaks = max(1, min(500, max_variable_peaks))
            if int(st.session_state.get("pb_top_n_filt", 15000)) > max_variable_peaks:
                st.session_state["pb_top_n_filt"] = max_variable_peaks
            top_n = col_f2.number_input(
                "Keep Top Variable Peaks (top_n)",
                min_value=min_variable_peaks,
                max_value=max_variable_peaks,
                value=max(min_variable_peaks, min(15000, max_variable_peaks)),
                step=1000,
                key="pb_top_n_filt",
                help="After filtering, retain at most 25,000 of the most variable peaks for clustering.",
            )

            # Filtering is intentionally reactive: changing any cutoff immediately
            # refreshes the matrix used by the clustering controls below.
            st.session_state.pop("pb_example_pending_filter", None)
            apply_filters_pb = True
            if apply_filters_pb:
                sig_series = pd.Series(sig_values, index=mat.index)
                n_above = (mat >= sig_cutoff).sum(axis=1)
                keep_sig = (sig_series >= sig_cutoff) & (n_above >= min_samp_above)
                mat_signal = mat[keep_sig]

                if var_metric == "sd":
                    v_filt = mat_signal.std(axis=1)
                elif var_metric == "var":
                    v_filt = mat_signal.var(axis=1)
                else:
                    m_med = mat_signal.median(axis=1)
                    v_filt = mat_signal.sub(m_med, axis=0).abs().median(axis=1)

                keep_var = v_filt >= var_cutoff
                mat_var = mat_signal[keep_var]

                row_variances = mat_var.var(axis=1)
                if top_n < len(mat_var):
                    top_idx = row_variances.nlargest(top_n).index
                    mat_filtered = mat_var.loc[top_idx]
                else:
                    mat_filtered = mat_var

                st.session_state['pb_filtered_mat'] = mat_filtered
                st.session_state['pb_step2_done'] = True
                st.caption(f"Filtered matrix: **{len(mat_filtered):,}** of **{len(mat):,}** peaks retained.")

        # ---------------------------------------------------------------------
        # STEP 3: MULTI-ALGORITHM CLUSTERING & CONTINUOUS HEATMAP
        # ---------------------------------------------------------------------
        if st.session_state.get('pb_step2_done') and 'pb_filtered_mat' in st.session_state:
            mat_filtered = st.session_state['pb_filtered_mat']

            st.divider()
            st.subheader("🔬 Step 3: Peak Clustering & Continuous Heatmap")

            available_methods = ["Dynamic Tree Cut (DTC)", "K-Means"]

            current_method_choice = st.session_state.get("pb_clustering_method", "Dynamic Tree Cut (DTC)")
            if current_method_choice not in available_methods:
                current_method_choice = "Dynamic Tree Cut (DTC)"
                st.session_state["pb_clustering_method"] = current_method_choice
            default_idx = available_methods.index(
                current_method_choice) if current_method_choice in available_methods else 0

            if current_method_choice == "Dynamic Tree Cut (DTC)":
                col_c1, col_c2, col_c3, col_c4 = st.columns([1.5, 1.8, 1.2, 1.0])

                selected_method = col_c1.selectbox(
                    "Clustering Algorithm",
                    options=available_methods,
                    index=default_idx,
                    key="pb_clustering_method",
                    help="Choose the algorithm used to group peaks with similar continuous signal patterns.",
                )

                dtc_criterion = col_c2.selectbox(
                    "Cut Criterion",
                    options=["Tree Height (distance)", "Target Count (maxclust)", "Local Jump (inconsistent)"],
                    index=0,
                    key="pb_dtc_criterion",
                    help="'Tree Height' cuts at a relative threshold. 'Target Count' forms k clusters from the tree."
                )

                if dtc_criterion == "Tree Height (distance)":
                    dtc_cut = col_c3.slider(
                        "Cut Height",
                        min_value=0.10, max_value=0.90, value=0.52, step=0.01,
                        key="pb_dtc_cut_slider_v4",
                        help="Lower cut heights generally produce more and smaller clusters.",
                    )
                    dtc_target_k = None
                elif dtc_criterion == "Target Count (maxclust)":
                    dtc_target_k = col_c3.number_input("Target (k)", 2, 30, 6, 1, key="pb_dtc_target_k", help="Request an approximate maximum number of clusters.")
                    dtc_cut = None
                else:
                    dtc_cut = col_c3.slider("Inconsistency", 0.5, 3.0, 1.5, 0.1, key="pb_dtc_incon_slider", help="Set the local linkage-jump threshold used to split the tree.")
                    dtc_target_k = None

                dtc_linkage = col_c4.selectbox(
                    "Linkage",
                    options=["ward", "average", "complete"],
                    index=0,
                    key="pb_dtc_linkage",
                    help="Choose how distances between peak clusters are combined.",
                )

                col_sub1, col_sub2, col_sub3, col_sub4 = st.columns([1.5, 1.1, 1.0, 1.4])

                deep_split = col_sub1.slider(
                    "DeepSplit Sensitivity",
                    min_value=0, max_value=4, value=2, step=1,
                    key="pb_dtc_deepsplit",
                    help="Higher values favor finer subdivision of large clusters.",
                )

                min_cluster_size = col_sub2.number_input(
                    "Min Cluster Size",
                    10, 2000, 150, 25,
                    key="pb_dtc_minsize_v4",
                    help="Clusters smaller than this threshold are pruned or reassigned.",
                )

                random_seed = col_sub3.number_input("Random Seed", value=42, key="pb_cont_seed", help="Use the same seed to reproduce stochastic clustering results.")

                with col_sub4:
                    st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
                    reassign_small = st.checkbox(
                        "Merge Pruned to Nearest",
                        value=True,
                        key="pb_dtc_reassign_small",
                        help="Assign peaks from pruned small groups to the nearest retained cluster.",
                    )

            else:
                col_c1, col_c2, col_c3 = st.columns([1.5, 1.5, 1.0])

                selected_method = col_c1.selectbox(
                    "Clustering Algorithm",
                    options=available_methods,
                    index=default_idx,
                    key="pb_clustering_method",
                    help="Choose the algorithm used to group peaks with similar continuous signal patterns.",
                )

                if selected_method == "K-Means":
                    k_val = col_c2.number_input("Number of Clusters (k)", 2, 50, 3, 1, key="pb_kmeans_k", help="Set the number of clusters created by K-means.")
                elif selected_method == "HDBSCAN":
                    if not HAS_HDBSCAN:
                        col_c2.error("❌ 'hdbscan' is not installed.")
                    min_pts = col_c2.number_input("HDBSCAN minPts", 5, 500, 50, 5, key="pb_hdb_pts", help="Set the minimum cluster size considered by HDBSCAN.")
                else:
                    pc_choice = col_c2.selectbox("Assign Clusters Along", ["PC1 Quartiles", "PC2 Quartiles"],
                                                 key="pb_pca_split", help="Choose which principal component defines the cluster quartiles.")

                random_seed = col_c3.number_input("Random Seed", value=42, key="pb_cont_seed", help="Use the same seed to reproduce stochastic clustering results.")

            # Heatmap maximum ceiling for either normalized or pre-transformed input.
            col_con1, _ = st.columns([2.5, 2.5])
            max_log2_ceiling = col_con1.slider(
                "Maximum displayed signal (log2)",
                min_value=2.0, max_value=float(np.ceil(mat_filtered.max().max())),
                value=float(min(10.0, np.ceil(np.percentile(mat_filtered.values, 99)))), step=0.5,
                key="pb_contrast_pct_slider",
                help="Clamps highest color intensity to this value so lower signal features remain clearly visible."
            )

            # -----------------------------------------------------------------
            # EXECUTE CLUSTERING & BUILD VISUALIZATION
            # -----------------------------------------------------------------
            run_clustering_pb = st.button(
                "🚀 Run Clustering & Generate Heatmap",
                type="primary",
                key="pb_run_cont_btn",
            ) or st.session_state.pop("pb_example_pending_cluster", False)
            if run_clustering_pb:
                with st.spinner(f"Executing {selected_method} on all {mat_filtered.shape[1]} samples..."):
                    mat_active = mat_filtered.copy()
                    active_cols = list(mat_active.columns)

                    # Latent Space via PCA on Standardized Features
                    r_mean = mat_active.mean(axis=1)
                    r_std = mat_active.std(axis=1).replace(0, 1)
                    mat_z = mat_active.sub(r_mean, axis=0).div(r_std, axis=0).fillna(0)

                    n_pcs = min(20, mat_z.shape[1], mat_z.shape[0] - 1)
                    pca = PCA(n_components=n_pcs, random_state=int(random_seed))
                    peak_scores = pca.fit_transform(mat_z.values)

                    if selected_method == "K-Means":
                        km = KMeans(n_clusters=int(k_val), random_state=int(random_seed), n_init=25, max_iter=100)
                        cluster_labels = km.fit_predict(peak_scores) + 1

                    elif selected_method == "Dynamic Tree Cut (DTC)":
                        hc = linkage(peak_scores, method=dtc_linkage)
                        max_d = hc[:, 2].max()

                        if dtc_criterion == "Tree Height (distance)":
                            raw_labels = fcluster(hc, t=dtc_cut * max_d, criterion='distance')
                        elif dtc_criterion == "Target Count (maxclust)":
                            raw_labels = fcluster(hc, t=int(dtc_target_k), criterion='maxclust')
                        else:
                            raw_labels = fcluster(hc, t=float(dtc_cut), criterion='inconsistent')

                        if deep_split > 0:
                            current_clusters = pd.Series(raw_labels).value_counts()
                            threshold_size = len(peak_scores) * max(0.12, (0.35 - (deep_split * 0.05)))
                            candidates = current_clusters[current_clusters > threshold_size].index.tolist()

                            next_new_lbl = raw_labels.max() + 1
                            refined_labels = raw_labels.copy()

                            for c_cand in candidates:
                                sub_idx = np.where(raw_labels == c_cand)[0]
                                if len(sub_idx) >= (min_cluster_size * 2):
                                    sub_scores = peak_scores[sub_idx]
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

                        label_counts = pd.Series(raw_labels).value_counts()
                        valid_clusters = label_counts[label_counts >= min_cluster_size].index.tolist()

                        if len(valid_clusters) < 2:
                            valid_clusters = label_counts.head(max(2, len(label_counts))).index.tolist()

                        valid_clusters.sort(key=lambda x: label_counts[x], reverse=True)

                        if reassign_small and len(valid_clusters) > 1:
                            centroids = {c: peak_scores[raw_labels == c].mean(axis=0) for c in valid_clusters}
                            centroid_matrix = np.array([centroids[c] for c in valid_clusters])
                            cluster_remap = {orig: new_id + 1 for new_id, orig in enumerate(valid_clusters)}

                            final_labels = []
                            for idx, lbl in enumerate(raw_labels):
                                if lbl in cluster_remap:
                                    final_labels.append(cluster_remap[lbl])
                                else:
                                    dists = np.linalg.norm(centroid_matrix - peak_scores[idx], axis=1)
                                    final_labels.append(int(np.argmin(dists)) + 1)
                            cluster_labels = np.array(final_labels)
                        else:
                            cluster_remap = {orig: new_id + 1 for new_id, orig in enumerate(valid_clusters)}
                            cluster_labels = np.array([cluster_remap.get(lbl, 0) for lbl in raw_labels])

                    elif selected_method == "HDBSCAN":
                        if not HAS_HDBSCAN:
                            st.error("Please install hdbscan (`pip install hdbscan`).")
                            st.stop()
                        hdb_model = hdbscan.HDBSCAN(min_cluster_size=int(min_pts))
                        raw_hdb_labels = hdb_model.fit_predict(peak_scores)
                        cluster_labels = np.array([lbl + 1 if lbl >= 0 else 0 for lbl in raw_hdb_labels])

                    else:
                        pc_idx = 0 if pc_choice == "PC1 Quartiles" else 1
                        comp_vals = peak_scores[:, pc_idx]
                        q1, q2, q3 = np.quantile(comp_vals, [0.25, 0.50, 0.75])
                        cluster_labels = np.digitize(comp_vals, bins=[q1, q2, q3]) + 1

                    sort_order = np.argsort(np.where(cluster_labels == 0, 999999, cluster_labels))
                    ordered_clusters = cluster_labels[sort_order]
                    ordered_peaks = mat_active.index[sort_order]
                    unique_clusters = np.unique(ordered_clusters)
                    n_clust = len(unique_clusters)

                    col_order, unclustered_col_indices = finite_correlation_sample_order(
                        mat_active.loc[ordered_peaks].values
                    )
                    ordered_samples = [active_cols[i] for i in col_order]

                    if unclustered_col_indices:
                        unclustered_names = [active_cols[i] for i in unclustered_col_indices]
                        preview = ", ".join(unclustered_names[:5])
                        if len(unclustered_names) > 5:
                            preview += f", and {len(unclustered_names) - 5} more"
                        st.warning(
                            "Correlation ordering skipped sample columns with constant or insufficient "
                            f"finite signal; they remain visible at the end of the heatmap: {preview}."
                        )

                    # DIRECT UNCENTERED LOG2 SIGNAL MATRIX
                    ordered_log2 = mat_active.loc[ordered_peaks, ordered_samples].copy()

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

                    meta_lookup = st.session_state.get('pb_custom_metadata')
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
                        lbl_mode = st.session_state.get('pb_saved_label_mode', "Full Name")
                        c_delim = st.session_state.get('pb_saved_delim', "_")
                        c_indices = st.session_state.get('pb_saved_indices', [0, 1])
                        auto_group = st.session_state.get('pb_saved_auto_group', False)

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
                                disp = clean_c

                            display_col_names.append(disp)

                    truncated_x_ticks = []
                    for name in display_col_names:
                        if len(name) > 18:
                            truncated_x_ticks.append(f"{name[:10]}...{name[-6:]}")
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

                    grid_customdata = np.empty((len(ordered_clusters), n_cols), dtype=object)
                    for r_idx in range(len(ordered_clusters)):
                        for c_idx in range(n_cols):
                            raw_sig = ordered_log2.values[r_idx, c_idx]
                            grid_customdata[r_idx, c_idx] = (
                                display_col_names[c_idx], sample_groups[c_idx], raw_sig,
                                str(ordered_peaks[r_idx]),
                            )

                    fig_log2 = make_subplots(
                        rows=2, cols=2,
                        row_heights=[0.035, 0.965],
                        column_widths=[0.04, 0.96],
                        shared_xaxes=True,
                        # Keep the left cluster strip synchronized with the
                        # main heatmap during interactive box/lasso zooming.
                        shared_yaxes="rows",
                        horizontal_spacing=0.015,
                        vertical_spacing=0.012
                    )

                    fig_log2.add_trace(go.Heatmap(
                        z=col_group_indices,
                        x=x_coords,
                        y=["Group"],
                        colorscale=group_color_map,
                        showscale=False,
                        customdata=np.array(
                            [[display_col_names[j], sample_groups[j]] for j in range(n_cols)]
                        ).reshape(1, n_cols, 2),
                        hovertemplate="<b>Sample:</b> %{customdata[0]}<br><b>Group:</b> %{customdata[1]}<extra></extra>"
                    ), row=1, col=2)

                    fig_log2.add_trace(go.Heatmap(
                        z=row_cluster_indices.reshape(-1, 1),
                        x=["Cluster"],
                        y=list(range(len(ordered_clusters))),
                        colorscale=cluster_color_map,
                        showscale=False,
                        hoverinfo="text",
                        text=[f"Cluster {c}" if c != 0 else "Cluster 0 (Noise/Pruned)" for c in ordered_clusters],
                        hovertemplate="<b>%{text}</b><extra></extra>"
                    ), row=2, col=1)

                    # MAIN HEATMAP: DIRECT LOG2 SIGNAL SCALING
                    fig_log2.add_trace(go.Heatmap(
                        z=ordered_log2.values,
                        x=x_coords,
                        y=list(range(len(ordered_clusters))),
                        colorscale='RdBu_r',  # Red-Blue diverging scale
                        zmin=0.0,  # Low signal: Blue
                        zmid=max_log2_ceiling / 2.0,  # Mid-point signal: Neutral / White
                        zmax=max_log2_ceiling,  # High signal: Red
                        customdata=grid_customdata,
                        colorbar=dict(
                            title=dict(text="Signal log2", side="top", font=dict(size=10, color="#111111")),
                            lenmode="fraction", len=0.28, thickness=12,
                            yanchor="top", y=1.0, x=1.02, xanchor="left",
                            outlinewidth=1, outlinecolor="#CBD5E1",
                            tickfont=dict(color="#111111", size=9)
                        ),
                        hovertemplate=(
                            "<b>Sample:</b> %{customdata[0]}<br><b>Group:</b> %{customdata[1]}"
                            "<br><b>Peak:</b> %{customdata[3]}<br>"
                            "<b>Signal log2:</b> %{customdata[2]:.2f}<extra></extra>"
                        )
                    ), row=2, col=2)

                    add_row_group_gaps(
                        fig_log2,
                        ordered_clusters,
                        axis_pairs=((3, 3), (4, 4)),
                    )

                    # Cluster Number Labels on Left Bar
                    cluster_centers = []
                    for c_val in unique_clusters:
                        c_indices = np.where(ordered_clusters == c_val)[0]
                        if len(c_indices) > 0:
                            cluster_centers.append({
                                'cluster': c_val,
                                'center': float(np.mean(c_indices)),
                                'text': f"C{c_val}" if c_val != 0 else "0"
                            })

                    for item in cluster_centers:
                        fig_log2.add_annotation(
                            xref="x3", yref="y3",
                            x="Cluster", y=item['center'],
                            text=f"<b>{item['text']}</b>",
                            showarrow=False,
                            font=dict(size=10, color="#FFFFFF" if item['cluster'] != 0 else "#333333"),
                            xanchor="center", yanchor="middle"
                        )

                    for i, g_val in enumerate(unique_groups):
                        fig_log2.add_trace(go.Scatter(
                            x=[None], y=[None], mode='markers',
                            marker=dict(size=10, symbol='square', color=group_hex[i]),
                            name=g_val, legendgroup="Group",
                            legendgrouptitle_text="Group", legendgrouptitle_font=dict(color="#111111", size=11),
                            showlegend=True
                        ))

                    for c_val in unique_clusters:
                        label_name = f"Cluster {c_val}" if c_val != 0 else "Cluster 0 (Noise/Pruned)"
                        fig_log2.add_trace(go.Scatter(
                            x=[None], y=[None], mode='markers',
                            marker=dict(size=10, symbol='square', color=cluster_hex_map[c_val]),
                            name=label_name, legendgroup="Clusters",
                            legendgrouptitle_text="Clusters" if c_val == unique_clusters[0] else None,
                            legendgrouptitle_font=dict(color="#111111", size=11) if c_val == unique_clusters[0] else None,
                            showlegend=True
                        ))

                    if selected_method == "K-Means":
                        method_info = f"K-Means (k={k_val})"
                    elif selected_method == "Dynamic Tree Cut (DTC)":
                        cut_str = f"Cut={dtc_cut:.2f}" if dtc_cut is not None else f"TargetK={dtc_target_k}"
                        method_info = f"DTC ({cut_str}, DeepSplit={deep_split}, MinSize={min_cluster_size})"
                    elif selected_method == "HDBSCAN":
                        method_info = f"HDBSCAN (minPts={min_pts})"
                    else:
                        method_info = f"PCA ({pc_choice})"

                    fig_log2.update_layout(
                        title=dict(
                            text=f"Continuous Regulatory Landscape — {method_info} ({len(ordered_log2):,} Peaks)",
                            font=dict(color="#111111", size=14)
                        ),
                        xaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
                        xaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
                        xaxis3=dict(showticklabels=False, fixedrange=True),
                        xaxis4=dict(
                            side='bottom',
                            tickangle=-45,
                            tickmode='array',
                            tickvals=x_coords,
                            ticktext=truncated_x_ticks,
                            showticklabels=n_cols <= 25,
                            tickfont=dict(color="#222222", size=9.5)
                        ),
                        yaxis1=dict(showticklabels=False, showgrid=False, zeroline=False),
                        yaxis2=dict(showticklabels=False, showgrid=False, zeroline=False),
                        yaxis3=dict(showticklabels=False, autorange='reversed', zeroline=False),
                        yaxis4=dict(
                            showticklabels=False, showgrid=False, zeroline=False, autorange='reversed',
                            title=None
                        ),
                        height=640, margin=dict(l=40, t=50, b=120, r=220),
                        template="plotly_white", paper_bgcolor='white', plot_bgcolor='white',
                        legend=dict(
                            y=0.65, x=1.02, yanchor="top", xanchor="left",
                            font=dict(size=10, color="#222222"),
                            bgcolor="rgba(255, 255, 255, 0.95)",
                            bordercolor="#E0E0E0", borderwidth=1
                        )
                    )

                    st.session_state['pb_cont_fig'] = fig_log2
                    st.session_state['pb_cluster_df'] = pd.DataFrame(
                        {'peak_id': ordered_peaks, 'cluster': ordered_clusters})
                    # Preserve the exact variable-peak subset and row/column order
                    # displayed above for downstream focused validation.
                    st.session_state['pb_display_matrix'] = ordered_log2.copy()
                    st.session_state['pb_display_groups'] = list(sample_groups)
                    st.session_state['pb_display_ceiling'] = float(max_log2_ceiling)
                    st.session_state['pb_variance_matrix'] = mat_active
                    st.session_state['pb_step3_done'] = True

        # -----------------------------------------------------------------
        # RENDER STEP 3 CONTINUOUS HEATMAP & EXPORTS
        # -----------------------------------------------------------------
        if st.session_state.get('pb_step3_done') and st.session_state.get('pb_cont_fig') is not None:
            render_adaptive_heatmap(
                st.session_state['pb_cont_fig'],
                key="pb_primary_heatmap",
            )
            render_plotly_figure_downloads(
                st.session_state['pb_cont_fig'],
                file_stem="PeakSig_Pseudobulk_Continuous_Heatmap",
                key_prefix="pb_cont_heatmap_download",
                width=1400,
                height=750,
            )

            st.markdown("#### 📦 Export Discovered Clusters & Variable Matrix")
            col_ex1, col_ex2 = st.columns(2)
            cluster_df = st.session_state['pb_cluster_df']
            var_mat = st.session_state['pb_variance_matrix']

            with col_ex1:
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "w") as zf:
                    for c_id in sorted(cluster_df['cluster'].unique()):
                        c_peaks = cluster_df[cluster_df['cluster'] == c_id]['peak_id']
                        bed_coords = c_peaks.str.extract(r'([^:]+):(\d+)-(\d+)')
                        bed_coords.columns = ['chrom', 'start', 'end']
                        bed_coords['chrom'] = bed_coords['chrom'].apply(
                            lambda x: x if str(x).startswith('chr') else f"chr{x}")
                        zf.writestr(f"cluster_{c_id}_peaks.bed", bed_coords.to_csv(sep="\t", header=False, index=False))

                st.download_button(
                    label="📥 Download Cluster BEDs (.ZIP)",
                    data=zip_buffer.getvalue(),
                    file_name="continuous_cluster_beds.zip",
                    mime="application/zip",
                    type="primary",
                    key="pb_dl_cont_zip"
                )

            with col_ex2:
                formatted_mat = var_mat.round(2)
                tsv_bytes = formatted_mat.to_csv(sep="\t", index=True).encode('utf-8')
                st.download_button(
                    label="📥 Download variable_matrix.tsv",
                    data=tsv_bytes,
                    file_name="variable_matrix.tsv",
                    mime="text/tab-separated-values",
                    type="secondary",
                    key="pb_dl_cont_tsv"
                )

        # ---------------------------------------------------------------------
        # STEP 4: PEAKSIG ENRICHMENT & MARKER DISCOVERY
        # ---------------------------------------------------------------------
        if st.session_state.get('pb_step3_done') and st.session_state.get('pb_cluster_df') is not None:
            st.divider()
            st.subheader("🎯 Step 4: Epigenetic Driver Discovery (PeakSig Enrichment)")
            st.info(
                "Identifies the specific transcription factors, histone marks, or cell-type markers "
                "driving each cluster by testing foreground peaks against the remainder of the clustered peaks."
            )

            cluster_df = st.session_state['pb_cluster_df']
            valid_clusters = sorted([c for c in cluster_df['cluster'].unique() if c != 0])
            target_clusters = valid_clusters
            st.caption(
                f"Each of the **{len(valid_clusters)}** discovered patterns will be analyzed independently."
            )

            st.markdown("#### Reference collection")
            sel_db_pb = render_database_selector(
                "Reference database",
                key="pb_db_choice",
                database_config=db_config,
            )
            is_single_track_db = is_single_observation_reference(sel_db_pb)
            default_min_tracks = 1 if is_single_track_db else 3
            min_db_peaks_pb, min_samp_pb = render_reference_filters(
                key_prefix=f"pb_reference_{sel_db_pb}",
                default_min_samples=default_min_tracks,
                min_samples_key=f"pb_min_samp_{sel_db_pb}",
                database_name=sel_db_pb,
            )
            min_overlap = st.number_input(
                "Min query peak overlaps",
                value=10,
                min_value=1,
                key="pb_min_over",
                help="Retain reference tracks sharing at least this many query peaks with a cluster.",
            )

            run_enrichment_pb = st.button(
                "🚀 Run Cluster Marker Discovery",
                type="primary",
                key="pb_btn_run_enrich",
            ) or st.session_state.pop("pb_example_pending_enrich", False)
            if run_enrichment_pb:
                if not target_clusters:
                    st.error("🚨 Please select at least one cluster to analyze.")
                else:
                    t0 = time.time()
                    try:
                        pbar_pb = st.progress(0, text="Initializing PeakSig Engine & Global Background...")
                        db_p = db_config[sel_db_pb]["path"]

                        m_df = load_database_mapping(db_config[sel_db_pb]["map"])
                        if m_df.index.name == 'track_id':
                            m_df = m_df.reset_index()

                        q_total_global = len(cluster_df)
                        bed_strings_global = cluster_df['peak_id'].str.replace(':', '\t', regex=False).str.replace('-',
                                                                                                                   '\t',
                                                                                                                   regex=False) + '\n'
                        bed_bytes_global = ''.join(bed_strings_global).encode('utf-8')

                        res_global = run_peaksig(db_p, bed_bytes_global, pbar=None)
                        res_global.set_index('track_id', inplace=True)
                        global_overlaps = res_global['exact_overlap_query_peaks'].rename('global_overlap')

                        all_results = []

                        for i, c_id in enumerate(target_clusters):
                            pbar_pb.progress(
                                int(((i + 0.5) / len(target_clusters)) * 100),
                                text=f"Scoring Cluster {c_id} against {sel_db_pb}..."
                            )

                            sub_df = cluster_df[cluster_df['cluster'] == c_id]
                            q_total_cluster = len(sub_df)

                            bed_strings = sub_df['peak_id'].str.replace(':', '\t', regex=False).str.replace('-', '\t',
                                                                                                            regex=False) + '\n'
                            bed_bytes = ''.join(bed_strings).encode('utf-8')

                            res_cluster = run_peaksig(db_p, bed_bytes, pbar=None)
                            res_cluster.set_index('track_id', inplace=True)

                            df_math = res_cluster[[
                                'track_name', 'track_bins_total',
                                'exact_overlap_query_peaks', 'giggle_score'
                            ]].join(
                                global_overlaps, how='inner'
                            )
                            df_math = df_math[df_math['track_bins_total'] >= min_db_peaks_pb].copy()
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

                            df_math['Cluster'] = f"Cluster {c_id}"
                            df_math['Cluster_ID'] = c_id
                            df_math['Overlap_Ratio'] = df_math['exact_overlap_query_peaks'] / q_total_cluster

                            all_results.append(df_math)

                        pbar_pb.progress(100, text="Finalizing results...")
                        pbar_pb.empty()

                        if all_results:
                            final_res = pd.concat(all_results, ignore_index=True)
                            final_res = build_enrichment_output(
                                final_res,
                                metadata=m_df,
                                reference_database=sel_db_pb,
                            )
                            st.session_state['pb_enrich_res'] = final_res
                            st.session_state['pb_active_enrich_db'] = sel_db_pb
                            st.session_state['pb_step4_done'] = True
                            st.session_state['download_archive']["tab4"]["table"] = final_res.copy()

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
                            valid_labels = valid_labels[valid_labels >= int(min_samp_pb)].index
                            agg_filtered = agg_summary[agg_summary['Display_Label'].isin(valid_labels)]

                            st.session_state['pb_cached_pivot_log2or'] = agg_filtered.pivot(index='Display_Label',
                                                                                            columns='Cluster_ID',
                                                                                            values='Log2OR').fillna(0)
                            st.session_state['pb_cached_pivot_giggle'] = agg_filtered.pivot(index='Display_Label',
                                                                                            columns='Cluster_ID',
                                                                                            values='giggle_score').fillna(0)
                            st.session_state['pb_cached_pivot_pval'] = agg_filtered.pivot(index='Display_Label',
                                                                                          columns='Cluster_ID',
                                                                                          values='MinusLog10Pval').fillna(0)
                            st.session_state['pb_cached_plot_label'] = p_label

                            st.session_state['pb_active_sort_col'] = "Global"
                            st.session_state['pb_active_sort_asc'] = False

                        else:
                            st.warning("⚠️ No tracks met the minimum overlap threshold for the selected clusters.")

                    except Exception as e:
                        st.error(f"🚨 Enrichment Error: {e}")
                        import traceback
                        st.code(traceback.format_exc())

            # -----------------------------------------------------------------
            # RENDER ENRICHMENT RESULTS (GLOBAL MAP + SUBTABS)
            # -----------------------------------------------------------------
            if st.session_state.get('pb_step4_done') and st.session_state.get('pb_enrich_res') is not None:
                full_enrichment_results_pb = st.session_state['pb_enrich_res'].copy()
                res_df = full_enrichment_results_pb.copy()
                is_single_track_db = is_single_observation_reference(
                    st.session_state.get('pb_active_enrich_db', sel_db_pb)
                )
                st.markdown("#### Refine factor and sample annotations")
                res_df, plot_label, enrichment_group_selection_pb = render_factor_grouping_controls(
                    res_df,
                    key_prefix="pb_step4_detail",
                    default_label=st.session_state.get('pb_cached_plot_label', 'track_name'),
                    database_name=st.session_state.get('pb_active_enrich_db', sel_db_pb),
                    prefer_broad_organ="ENCODE" in str(
                        st.session_state.get('pb_active_enrich_db', sel_db_pb)
                    ).upper(),
                    return_selection=True,
                )
                top_col_pb, min_col_pb, _ = st.columns([1.2, 1.2, 1.6])
                top_groups_pb = top_col_pb.number_input(
                    "Top Factors/Groups",
                    min_value=1,
                    max_value=500,
                    value=25,
                    step=1,
                    key="pb_step4_top_groups_v2",
                    help=("Limits only the number of ranked categories displayed. Every track in each "
                          "displayed category is retained in its boxplot."),
                )
                min_box_samples_pb = render_minimum_boxplot_samples(
                    key_prefix="pb_boxplot",
                    container=min_col_pb,
                    database_name=st.session_state.get('pb_active_enrich_db', sel_db_pb),
                )
                primary_enrich_metric, metric_column = render_boxplot_controls(
                    key_prefix="pb_boxplot",
                    metric_key="pb_primary_metric_choice",
                )

                if not res_df.empty:
                    res_df['Display_Label'] = res_df[plot_label].fillna(
                        res_df.get('track_name', res_df['track_id']).astype(str)
                    )
                    filtered_summary = res_df.groupby(['Display_Label', 'Cluster_ID']).agg({
                        'Log2OR': 'median', 'giggle_score': 'median',
                        'MinusLog10Pval': 'max', 'track_id': 'count',
                    }).reset_index()
                    valid_labels = filtered_summary.groupby('Display_Label')['track_id'].sum()
                    valid_labels = valid_labels[valid_labels >= min_samp_pb].index
                    filtered_summary = filtered_summary[filtered_summary['Display_Label'].isin(valid_labels)]
                    st.session_state['pb_cached_pivot_log2or'] = filtered_summary.pivot(
                        index='Display_Label', columns='Cluster_ID', values='Log2OR').fillna(0)
                    st.session_state['pb_cached_pivot_giggle'] = filtered_summary.pivot(
                        index='Display_Label', columns='Cluster_ID', values='giggle_score').fillna(0)
                    st.session_state['pb_cached_pivot_pval'] = filtered_summary.pivot(
                        index='Display_Label', columns='Cluster_ID', values='MinusLog10Pval').fillna(0)
                    st.session_state['pb_cached_plot_label'] = plot_label
                else:
                    st.session_state['pb_cached_pivot_log2or'] = pd.DataFrame()
                    st.session_state['pb_cached_pivot_giggle'] = pd.DataFrame()
                    st.session_state['pb_cached_pivot_pval'] = pd.DataFrame()
                    st.session_state['pb_cached_plot_label'] = plot_label

                enriched_cluster_ids = sorted(res_df['Cluster_ID'].unique())
                tab_names = [f"Cluster {cid}" for cid in enriched_cluster_ids] + ["🌐 All Clusters Overview"]
                enrich_tabs = st.tabs(tab_names)

                with enrich_tabs[len(enriched_cluster_ids)]:
                    if ('pb_cached_pivot_log2or' in st.session_state and
                            not st.session_state['pb_cached_pivot_log2or'].empty):
                        sort_key = "pb_active_sort_col"
                        asc_key = "pb_active_sort_asc"

                        if sort_key not in st.session_state:
                            st.session_state[sort_key] = "Global"
                        if asc_key not in st.session_state:
                            st.session_state[asc_key] = False

                        pivoted_log2or = st.session_state['pb_cached_pivot_log2or']
                        pivoted_giggle = st.session_state['pb_cached_pivot_giggle']
                        pivoted_pval = st.session_state['pb_cached_pivot_pval']
                        plot_label = st.session_state.get('pb_cached_plot_label', plot_label)

                        view_layout = st.radio(
                            "Heatmap Display Layout",
                            options=["Side-by-Side (Log2OR & GIGGLE)", "Log2(Odds Ratio) Only", "GIGGLE Score Only"],
                            horizontal=True,
                            key="pb_view_layout_choice",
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
                                key="pb_num_factors_slider",
                                help="Limit the overview heatmap to the strongest-ranked factors.",
                            )

                        auto_or = float(
                            np.percentile(np.abs(pivoted_log2or.values[pivoted_log2or.values != 0]), 90)) if np.any(
                            pivoted_log2or.values != 0) else 1.5
                        sat_limit_or = col_ctrl2.slider(
                            "Log2OR Saturation (± Limit)",
                            min_value=0.5, max_value=4.0,
                            value=max(0.8, min(2.5, round(auto_or, 1))), step=0.1,
                            key="pb_sat_or_slider",
                            help="Clamps Log2OR color extremes so subtle enrichments pop."
                        )

                        stable_top = pivoted_log2or.abs().max(axis=1).sort_values(ascending=False).head(
                            max_features_to_show).index
                        sub_log2or = pivoted_log2or.loc[stable_top]
                        sub_giggle = pivoted_giggle.loc[stable_top]
                        sub_pval = pivoted_pval.loc[stable_top]

                        active_sort = st.session_state[sort_key]
                        is_asc = st.session_state[asc_key]

                        if active_sort != "Global" and active_sort in sub_log2or.columns:
                            target_metric = sub_log2or[active_sort] if "GIGGLE" not in view_layout else sub_giggle[active_sort]
                            ordered_factors = target_metric.sort_values(ascending=is_asc).index
                            status_text = f"Sorted by **Cluster {active_sort}** ({'Ascending ▲' if is_asc else 'Descending ▼'})"
                        else:
                            ordered_factors = sub_log2or.max(axis=1).sort_values(ascending=is_asc).index
                            status_text = f"Sorted by **Global Maximum** ({'Ascending ▲' if is_asc else 'Descending ▼'})"

                        col_ctrl3.markdown(f"<div style='padding-top:25px;'>{status_text}</div>",
                                           unsafe_allow_html=True)

                        st.markdown("**Click a column header to re-sort rows across all panels:**")
                        header_cols = st.columns([1.5] + [1.0] * len(enriched_cluster_ids))

                        if header_cols[0].button("🌐 Global", key="pb_btn_sort_global", use_container_width=True):
                            if st.session_state[sort_key] == "Global":
                                st.session_state[asc_key] = not st.session_state[asc_key]
                            else:
                                st.session_state[sort_key] = "Global"
                                st.session_state[asc_key] = False
                            st.rerun()

                        for idx, cid in enumerate(enriched_cluster_ids, start=1):
                            arrow = "▲" if (st.session_state[sort_key] == cid and is_asc) else (
                                "▼" if st.session_state[sort_key] == cid else "⇅")
                            if header_cols[idx].button(f"C{cid} {arrow}", key=f"pb_btn_sort_{cid}",
                                                       use_container_width=True):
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
                            formatted_flat = np.array(
                                [f"{v:,.0f}" if v >= 1.0 else "" for v in vals_giggle_raw.values.flatten()])
                            cell_text_giggle = formatted_flat.reshape(vals_giggle_raw.shape)
                        else:
                            cell_text_giggle = None

                        chart_height = max(450, (len(ordered_factors) * 22) + 120)
                        col_labels = [f"Cluster {c}" for c in vals_or.columns]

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
                                    f"<b>Cluster:</b> {c_name}<br>"
                                    f"<b>Log2OR:</b> {or_v:.3f}<br>"
                                    f"<b>GIGGLE Score:</b> {gig_v:,.1f}<br>"
                                    f"<b>-Log10(P-val):</b> {pv_v:.2f}"
                                )
                                custom_hover_giggle[r_i, c_i] = (
                                    f"<b>Factor:</b> {f_name}<br>"
                                    f"<b>Cluster:</b> {c_name}<br>"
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
                                    title=dict(text="Log2(OR)" if is_or else "GIGGLE Relative<br>(Column Scaled)",
                                               side="top"),
                                    tickvals=[-sat_limit_or, 0, sat_limit_or] if is_or else [0.0, 0.5, 1.0],
                                    ticktext=[f"-{sat_limit_or:.1f}", "0", f"+{sat_limit_or:.1f}"] if is_or else ["0",
                                                                                                                  "Mid",
                                                                                                                  "Top (≥p95)"],
                                    lenmode="pixels", len=160, thickness=14, yanchor="top", y=1.0, x=1.02
                                ),
                                hovertemplate="%{customdata}<extra></extra>"
                            ))
                            fig_overview.update_layout(
                                title=dict(
                                    text=f"Epigenetic Driver Overview — {'Log2(Odds Ratio)' if is_or else 'GIGGLE Scores'}",
                                    font=dict(size=13)),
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
                                key="pb_global_enrich_plot",
                            )

                    else:
                        st.warning(
                            f"⚠️ No features passed the minimum threshold of {min_samp_pb} tracks per label.")

                # --- SUBTABS 1..N: INDIVIDUAL CLUSTER PROFILES ---
                plot_label = st.session_state.get('pb_cached_plot_label', plot_label)
                for tab_idx, cid in enumerate(enriched_cluster_ids):
                    with enrich_tabs[tab_idx]:
                        c_data = res_df[res_df['Cluster_ID'] == cid].copy()

                        # Preserve every observation within each displayed box.
                        # Top Factors/Groups limits categories only.
                        df_source = c_data.copy()
                        if not is_single_track_db:
                            group_sizes = df_source.groupby(plot_label, observed=True)["track_id"].transform("size")
                            df_source = df_source[group_sizes >= min_box_samples_pb].copy()

                        if df_source.empty:
                            st.warning(
                                f"⚠️ No rows for Cluster {cid} have at least "
                                f"{min_box_samples_pb} samples."
                            )
                        else:
                            ord_c = (
                                df_source.groupby(plot_label)[metric_column]
                                .median()
                                .sort_values(ascending=False)
                                .head(int(top_groups_pb))
                                .index
                            )
                            df_plot_c = df_source[df_source[plot_label].isin(ord_c)].copy()

                            st.subheader(f"🌐 Cluster {cid}: Driver Profile ({plot_label.capitalize()})")

                            max_tracks_per_group = df_plot_c.groupby(plot_label)['track_id'].count().max()
                            is_agg = max_tracks_per_group > 1 and not is_single_track_db

                            h_data = ['exact_overlap_query_peaks', 'Pval', 'FDR_qval', 'track_name', 'Log2OR',
                                      'MinusLog10Pval']
                            for c in ['Ontology', 'Tissue', 'Factor', 'Cell_Type', 'Cell_line', 'broad_organ']:
                                if c in df_plot_c.columns and c != plot_label and c not in h_data:
                                    h_data.append(c)

                            chart_height = categorical_plot_height(len(ord_c), has_legend=bool(is_agg))

                            if is_agg:
                                fig_c = px.box(
                                    df_plot_c, x=metric_column, y=plot_label, color=plot_label,
                                    category_orders={plot_label: list(ord_c)}, hover_data=h_data,
                                    template='simple_white', height=chart_height,
                                    points=False,
                                    color_discrete_sequence=px.colors.qualitative.Plotly
                                )
                                fig_c = add_bordered_boxplot_points(
                                    fig_c, df_plot_c, x=metric_column, y=plot_label,
                                    category_order=list(ord_c),
                                    force_bar=is_single_track_db,
                                    settings_key_prefix="pb_boxplot",
                                )
                            else:
                                fig_c = px.bar(
                                    df_plot_c, x=metric_column, y=plot_label, color=plot_label,
                                    category_orders={plot_label: list(ord_c)}, hover_data=h_data,
                                    orientation='h', template='simple_white', height=chart_height,
                                    color_discrete_sequence=px.colors.qualitative.Plotly
                                )
                                for trace in fig_c.data:
                                    trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                    trace.marker.line.width = 1

                            if metric_column == "Log2OR":
                                fig_c.add_vline(x=0, line_dash="dash", line_color="red", line_width=2)

                            fig_c.update_layout(
                                showlegend=bool(is_agg), bargap=0.45, violingap=0.45,
                                yaxis={'autorange': True, 'showgrid': False, 'showline': False},
                                xaxis={
                                    'side': 'top', 'showgrid': True, 'gridwidth': 1,
                                    'gridcolor': "rgba(200, 200, 200, 0.4)", 'showline': False, 'zeroline': False,
                                    'title': fig_c.layout.xaxis.title.text if is_agg else primary_enrich_metric
                                },
                                font=dict(size=18), margin=dict(l=150, t=80, b=20, r=20)
                            )

                            fig_c.update_xaxes(tickfont=dict(size=17), title_font=dict(size=19))
                            fig_c.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))

                            for i in range(len(ord_c) - 1):
                                fig_c.add_hline(y=i + 0.5, line_width=1, line_color="rgba(128, 128, 128, 0.08)",
                                                layer="below")
                            for i in range(0, len(ord_c), 2):
                                fig_c.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.03)",
                                                layer="below", line_width=0)

                            render_responsive_plotly_chart(
                                fig_c, key=f"pb_cluster_{cid}_plot_t1", viewport_fraction=0.5
                            )

                            # --- INDIVIDUAL CLUSTER DOWNLOADS: SVG & TABLES ---
                            render_plotly_figure_downloads(
                                fig_c,
                                file_stem=f"PeakSig_Cluster_{cid}_Profile",
                                key_prefix=f"pb_cluster_{cid}_profile",
                                width=1200,
                                height=chart_height + 80,
                            )
                            col_p_dl2, col_p_dl3 = st.columns(2)
                            col_p_dl2.download_button(
                                label=f"📋 Download Cluster {cid} Factors (.CSV)",
                                data=build_enrichment_output(
                                    df_plot_c,
                                    reference_database=st.session_state.get('pb_active_enrich_db', sel_db_pb),
                                ).to_csv(index=False).encode('utf-8'),
                                file_name=f"PeakSig_Cluster_{cid}_Factors.csv",
                                mime="text/csv",
                                key=f"pb_dl_cluster_{cid}_csv"
                            )
                            combined_download = res_df.copy()
                            combined_download.insert(
                                0, "Input_or_Group",
                                combined_download['Cluster_ID'].map(lambda value: f"Cluster {value}"),
                            )
                            combined_download = build_enrichment_output(
                                combined_download,
                                reference_database=st.session_state.get('pb_active_enrich_db', sel_db_pb),
                            )
                            col_p_dl3.download_button(
                                "📥 Download all cluster tables",
                                combined_download.to_csv(index=False).encode("utf-8"),
                                "PeakSig_All_Pseudobulk_Cluster_Tables.csv",
                                "text/csv",
                                key=f"pb_dl_all_tables_{cid}",
                                use_container_width=True,
                            )

                # Keep focused validation outside the overview/cluster tabs so it is
                # a persistent workflow step, independent of the selected result tab.
                focused_clusters_pb = st.session_state.get("pb_cluster_df")
                focused_source_pb = st.session_state.get("pb_display_matrix")
                if (
                    focused_clusters_pb is not None
                    and "peak_id" in focused_clusters_pb.columns
                    and focused_source_pb is not None
                ):
                    render_cluster_focused_validation(
                        step_title="Step 5",
                        key_prefix="pb_focused",
                        cluster_df=focused_clusters_pb,
                        source_matrix=focused_source_pb,
                        enrichment_results=full_enrichment_results_pb,
                        active_database=st.session_state.get("pb_active_enrich_db", sel_db_pb),
                        metric_column=metric_column,
                        cluster_label="Cluster",
                        sample_metadata=st.session_state.get("pb_custom_metadata"),
                        source_column_groups=st.session_state.get("pb_display_groups"),
                        continuous_source=True,
                        continuous_ceiling=st.session_state.get("pb_display_ceiling"),
                        enrichment_group_filter=enrichment_group_selection_pb,
                    )
                elif focused_clusters_pb is not None:
                    st.info(
                        "Re-run Step 3 once to save the displayed peak subset and "
                        "sample ordering for focused validation."
                    )

                # Final page section: retain only the complete track-level table.
                st.divider()
                st.markdown("#### 📋 Consolidated Multi-Cluster Results")
                sorted_df = res_df.sort_values(
                    by=['Cluster_ID', 'Log2OR'], ascending=[True, False]
                )
                complete_export = build_enrichment_output(
                    sorted_df,
                    reference_database=st.session_state.get('pb_active_enrich_db', sel_db_pb),
                )
                display_table = build_enrichment_display_table(
                    complete_export,
                    grouping_column="Cluster",
                    grouping_label="Cluster",
                )
                _, consolidated_download_col = st.columns([3, 1])
                consolidated_download_col.download_button(
                    label="📥 Download Full Detailed Records (.CSV)",
                    data=complete_export.to_csv(index=False).encode('utf-8'),
                    file_name="PeakSig_Cont_All_Track_Records.csv",
                    mime="text/csv",
                    key="pb_dl_all_records_csv",
                    use_container_width=True,
                )
                st.dataframe(
                    display_table.head(1000).style.format(
                        enrichment_display_formatters(display_table),
                        na_rep="-",
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
