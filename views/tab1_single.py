# =========================================================================
# --- TAB 1: SAMPLE ENRICHMENT ANALYSIS (ENCODE INTEGRATED) ---
# =========================================================================
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from config import database_defaults, database_id, db_config
from utils import (
    add_fdr_qvalues,
    build_enrichment_display_table,
    build_enrichment_output,
    enrichment_display_formatters,
    load_database_mapping,
    merge_track_metadata,
    run_peaksig,
)
from peaksig.ui_databases import render_database_selector
from peaksig.ui_grouping import (
    add_bordered_boxplot_points,
    available_grouping_columns,
    categorical_plot_height,
    count_grouping_values,
    find_column,
    is_single_observation_reference,
    render_grouping_annotation_filter,
    render_responsive_plotly_chart,
)
from peaksig.ui_shell import (
    persistent_file_uploader,
    render_boxplot_controls,
    render_minimum_boxplot_samples,
    render_plotly_figure_downloads,
    render_reference_filters,
    render_runtime_notice,
)
from peaksig.example_workflows import (
    activate_example,
    render_example_banner,
    render_example_download,
)
from views.reference_colocalization import render_reference_colocalization


def render_tab1(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🔬 Reference Enrichment")
            st.info("Profiles the overall overlap between your query peaks and the selected reference database.")

        # 1. PARAMETER FORM & UPLOAD
        if 't1_uploader_counter' not in st.session_state:
            st.session_state['t1_uploader_counter'] = 0
        example_upload_key = f"s_up_{st.session_state['t1_uploader_counter']}"

        input_col, database_col = st.columns(2, vertical_alignment="top")
        with input_col:
            with st.container(border=True):
                query_title_col, example_col, download_col = st.columns(
                    [2.5, 1, 1.15], vertical_alignment="center"
                )
                query_title_col.markdown("#### Query regions")
                example_col.button(
                    "🧪 Run example",
                    key="s_example_btn",
                    width="stretch",
                    on_click=activate_example,
                    args=("reference_sclc",),
                    kwargs={
                        "description_key": "s_example_id",
                        "upload_key": example_upload_key,
                        "state_values": {
                            "s_db_context": "All",
                            "s_db_assay": "All",
                            "s_db": "Cistrome Tranfac",
                            "tab1_executed": False,
                            "s_run_time": 0.0,
                        },
                        "clear_keys": ("s_multi_res",),
                        "pending_keys": (
                            "s_example_pending_run",
                            "s_example_pending_coloc",
                        ),
                        "highlight_keys": (
                            example_upload_key,
                            "s_db_context",
                            "s_db_assay",
                            "s_db",
                        ),
                    },
                )
                with download_col:
                    render_example_download("reference_sclc")
                uploaded_files = persistent_file_uploader(
                    "Upload BED/narrowPeak/broadPeak",
                    type=["bed", "broadPeak", "narrowPeak"],
                    accept_multiple_files=True,
                    key=example_upload_key,
                    help="Upload one or more hg38 genomic-region files. Each file is analyzed independently against the selected reference collection.",
                )
                btn_col1, btn_col2 = st.columns(2)
                submit_tab1 = btn_col1.button("🚀 Run Analysis", type="primary", width="stretch")
                reset_tab1 = btn_col2.button("🗑 Clear / Reset All", width="stretch")
            render_example_banner("s_example_id")

        with database_col:
            with st.container(border=True):
                st.markdown("#### Reference collection")
                selected_db_s = render_database_selector(
                    "Reference database",
                    key="s_db",
                    database_config=db_config,
                    help="Choose the indexed reference collection used to test overlap enrichment.",
                    assay_help="Filter the available reference collections by assay or biological content.",
                )
                min_peaks_s, min_samp_s = render_reference_filters(
                    key_prefix="s_reference",
                    min_peaks_key="s_peak_filt",
                    min_samples_key="s_min",
                    database_name=selected_db_s,
                )

        # Reset handler to clear uploaded files and previous results
        if reset_tab1:
            st.session_state['t1_uploader_counter'] += 1
            st.session_state['tab1_executed'] = False
            st.session_state['s_run_time'] = 0.0
            st.session_state.pop('s_multi_res', None)
            st.session_state.pop('s_example_id', None)
            st.session_state.pop('s_example_pending_run', None)
            st.session_state.pop('s_example_pending_coloc', None)
            for state_key in list(st.session_state):
                if state_key.startswith("s_coloc_"):
                    st.session_state.pop(state_key, None)
            if 'download_archive' in st.session_state and 'tab1' in st.session_state['download_archive']:
                st.session_state['download_archive']["tab1"] = {"table": None, "plot": None}
            st.rerun()

        if 'tab1_executed' not in st.session_state:
            st.session_state['tab1_executed'] = False
        if 's_run_time' not in st.session_state:
            st.session_state['s_run_time'] = 0.0

        # Parallel Worker Helper Function
        def process_single_bed(file_obj, db_path, min_peaks, map_df, is_encode):
            bed_bytes = file_obj.getvalue()
            res = run_peaksig(db_path, bed_bytes, pbar=None)
            res = res[res['track_bins_total'] >= min_peaks].copy()

            df = res[['track_id', 'track_name', 'track_bins_total', 'giggle_score', 'odds_ratio', 'fisher_pvalue']].copy()
            df['Observed Hits'] = res['exact_overlap_query_peaks'].fillna(0).astype(int)

            for optional_col in ['exact_overlap_track_peaks', 'exact_overlap_bases_pairwise', 'local_jaccard', 'global_jaccard', 'track_peaks_total']:
                if optional_col in res.columns:
                    df[optional_col] = res[optional_col]

            df['Log2OR'] = np.log2(df['odds_ratio'].replace(0, 0.001))
            df = add_fdr_qvalues(df, pval_col='fisher_pvalue')

            if is_encode:
                clean_pat = r'(\.bed|\.narrowPeak|\.broadPeak|\.gz|\.se|\.pe).*$'
                df['match_key'] = df['track_name'].astype(str).str.strip().str.replace(clean_pat, '', regex=True)
                map_df_proc = map_df.copy()
                map_df_proc['match_key'] = map_df_proc['track_name'].astype(str).str.strip().str.replace(clean_pat, '', regex=True)
                map_df_unique = map_df_proc.drop_duplicates(subset=['match_key']).copy()

                metadata_cols = [c for c in map_df_unique.columns if c not in ['track_name', 'track_id', 'match_key']]
                cols_to_pull = list(dict.fromkeys(['match_key'] + metadata_cols))

                merged_df = pd.merge(df, map_df_unique[cols_to_pull], on='match_key', how='left')

                # Fallback to numeric track_id if join was uninformative
                if 'Factor' in map_df.columns and ('Factor' not in merged_df.columns or merged_df['Factor'].isna().all()):
                    df['track_id_num'] = pd.to_numeric(df['track_id'], errors='coerce')
                    map_df_id = map_df.drop_duplicates(subset=['track_id']).copy()
                    map_df_id['track_id_num'] = pd.to_numeric(map_df_id['track_id'], errors='coerce')
                    cols_id = list(dict.fromkeys(['track_id_num'] + [c for c in map_df_id.columns if c not in ['track_id', 'track_name', 'match_key', 'track_id_num']]))
                    merged_df = pd.merge(df, map_df_id[cols_id], on='track_id_num', how='left')

                cols_drop = [c for c in ['match_key', 'track_id_num'] if c in merged_df.columns]
                if cols_drop:
                    merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()].drop(columns=cols_drop, errors='ignore')
            else:
                merged_df = merge_track_metadata(df, map_df)

            return file_obj.name, merged_df

        # 2. PIPELINE EXECUTION
        if submit_tab1 or st.session_state.pop("s_example_pending_run", False):
            if not uploaded_files:
                st.warning("Please upload at least one query BED file before submitting.")
            else:
                try:
                    start_time = time.time()
                    pbar = st.progress(0, text=f"Initializing analysis across {len(uploaded_files)} sample(s)...")
                    db_p = db_config[selected_db_s]["path"]
                    map_path = db_config[selected_db_s]["map"]
                    map_df = load_database_mapping(map_path)

                    pbar.progress(20, text="Running parallel PeakSig enrichment...")

                    is_encode = (database_id(selected_db_s) or "").startswith("encode_")
                    # Each Rust process is allocated up to six Rayon threads.
                    # Run multi-file queries sequentially so one user workflow
                    # cannot multiply that allocation across concurrent jobs.
                    max_workers = 1
                    results_dict = {}

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = [
                            executor.submit(process_single_bed, f, db_p, min_peaks_s, map_df, is_encode)
                            for f in uploaded_files
                        ]
                        for i, future in enumerate(futures, 1):
                            fname, res_df = future.result()
                            results_dict[fname] = res_df
                            progress_pct = int(20 + (75 * (i / len(futures))))
                            pbar.progress(progress_pct, text=f"Processed ({i}/{len(futures)}): {fname}")

                    if results_dict and all(
                        frame.attrs.get("peaksig_metadata_join") == "unavailable"
                        for frame in results_dict.values()
                    ):
                        st.warning(
                            "This database's metadata file has no track_id or track_name column. "
                            "Enrichment results are shown by database track name without label-level metadata."
                        )

                    st.session_state['s_multi_res'] = results_dict
                    st.session_state['tab1_executed'] = True
                    st.session_state['s_run_time'] = time.time() - start_time
                    st.session_state['s_db_active'] = selected_db_s

                    if 'download_archive' in st.session_state:
                        first_key = list(results_dict.keys())[0]
                        st.session_state['download_archive']["tab1"]["table"] = results_dict[first_key].copy()

                    pbar.progress(100, text="Finalizing results...")
                    pbar.empty()

                except subprocess.CalledProcessError as e:
                    st.error(f"🚨 Rust Backend Crashed!\n\n**Error Code:** {e.returncode}\n**Details:** {e.stderr}")
                except Exception as e:
                    st.error(f"Execution Error: {e}")

        if not st.session_state.get('tab1_executed'):
            render_runtime_notice()

        # 3. RESULTS DISPLAY & RENDERING
        if st.session_state.get('tab1_executed') and 's_multi_res' in st.session_state:
            st.info(f"Execution Time: {st.session_state['s_run_time']:.2f} seconds")

            results_dict = st.session_state['s_multi_res']
            file_names = list(results_dict.keys())
            active_db_key = st.session_state.get('s_db_active', selected_db_s)
            active_db = active_db_key.upper()
            active_db_id = database_id(active_db_key) or ""
            active_defaults = database_defaults(active_db_key)

            is_histone = active_db_id == "encode_histone"
            is_tf = active_db_id == "encode_tfs"
            is_atac = active_db_id == "encode_atac_encode_only"
            is_cistrome_accessibility = active_db_id == "cistrome_chromatin_accessibility"
            is_sclc_reference = active_db_id == "sclc_cell_line"
            is_nci60_reference = active_db_id == "nci_60_cell_line"
            is_encode_modality = is_histone or is_tf or is_atac
            has_factor_metadata = any(
                "Factor" in frame.columns and frame["Factor"].notna().any()
                for frame in results_dict.values()
            )

            # Subtitle placed first
            st.subheader("Refine factor and sample annotations")

            # -----------------------------------------------------------------
            # GLOBAL FILTER PANEL (PLACED DIRECTLY BELOW SUBTITLE, ABOVE TABS)
            # -----------------------------------------------------------------
            global_sel_factor = "ALL Factors"
            global_sel_group = "None (General Enrichment)"
            global_top_n = 25
            global_dot_size_metric = "Enrichment Score"
            global_min_box_samples = 1
            global_group_filter = None
            global_cancer_scope = "Both"
            global_selected_fill_categories = None

            if has_factor_metadata:
                # Grouping candidates across all samples
                available_group_cols = []
                for f_df in results_dict.values():
                    for candidate in available_grouping_columns(f_df):
                        if candidate not in available_group_cols:
                            available_group_cols.append(candidate)

                grouping_options = ["None (General Enrichment)"] + (available_group_cols if available_group_cols else ["track_name"])

                # Factor list across all samples
                all_factors_set = set()
                for f_df in results_dict.values():
                    if 'Factor' in f_df.columns:
                        valid_f = [
                            str(x) for x in f_df['Factor'].dropna().unique()
                            if str(x).lower() not in ["nan", "none", "", "na", "unannotated"]
                        ]
                        all_factors_set.update(valid_f)

                factor_options = ["ALL Factors"] + sorted(list(all_factors_set))
                total_factors_count = len(all_factors_set) if all_factors_set else 1

                # Render the four primary boxplot controls side-by-side.
                col_g1, col_g2, col_g3, col_g4 = st.columns([1.5, 1.5, 1.2, 1.1])

                if not is_atac:
                    configured_factor = active_defaults.get("target_factor")
                    default_factor_index = (
                        factor_options.index(configured_factor)
                        if configured_factor in factor_options
                        else 0
                    )
                    factor_state_suffix = (
                        "cistrome_accessibility" if is_cistrome_accessibility else active_db
                    )
                    global_sel_factor = col_g1.selectbox(
                        "Target Factor",
                        options=factor_options,
                        index=default_factor_index,
                        key=f"t1_global_factor_ctrl::{factor_state_suffix}",
                        help="Select one factor for context-specific plots, or keep all factors for a global enrichment profile."
                    )
                elif is_atac:
                    col_g1.text_input("Active Modality", value="ATAC (All Samples)", disabled=True, key="t1_global_atac_ctrl", help="ATAC collections contain one active accessibility modality across all tracks.")
                    global_sel_factor = "ATAC"

                broad_organ_option = next(
                    (option for option in grouping_options if str(option).lower() == "broad_organ"),
                    None,
                )
                organ_option = next(
                    (option for option in grouping_options if str(option).lower() == "organ"),
                    None,
                )
                oncotree1_option = next(
                    (option for option in grouping_options if str(option).lower() == "oncotree1"),
                    None,
                )
                configured_group = active_defaults.get("grouping_annotation")
                if configured_group in grouping_options:
                    default_group_index = grouping_options.index(configured_group)
                elif (
                    is_nci60_reference
                    and global_sel_factor != "ALL Factors"
                    and oncotree1_option is not None
                ):
                    default_group_index = grouping_options.index(oncotree1_option)
                elif (
                    is_encode_modality
                    and not is_atac
                    and global_sel_factor != "ALL Factors"
                    and broad_organ_option is not None
                ):
                    default_group_index = grouping_options.index(broad_organ_option)
                else:
                    default_group_index = 0
                global_sel_group = col_g2.selectbox(
                    "Grouping Annotation",
                    options=grouping_options,
                    index=default_group_index,
                    key=f"t1_global_group_ctrl::{factor_state_suffix if not is_atac else active_db}::{global_sel_factor}",
                    help="Choose the annotation field used to aggregate reference tracks into plotted rows."
                )

                # With one selected factor, Top Factors/Groups controls the
                # grouping categories (for example all four SCLC subtypes), not
                # the number of available factors.
                displayed_category_count = total_factors_count
                if (
                    global_sel_group != "None (General Enrichment)"
                    and (global_sel_factor != "ALL Factors" or is_atac)
                ):
                    displayed_category_count = count_grouping_values(
                        list(results_dict.values()),
                        global_sel_group,
                        factor_value=None if is_atac else global_sel_factor,
                    )
                displayed_category_count = max(1, displayed_category_count)
                max_selectable_count = displayed_category_count
                if displayed_category_count <= 40 or is_histone:
                    default_display_n = displayed_category_count
                else:
                    default_display_n = min(25, displayed_category_count)

                global_top_n = col_g3.number_input(
                    "Top Factors/Groups",
                    min_value=1,
                    max_value=max_selectable_count,
                    value=max(1, default_display_n),
                    step=1,
                    key=f"t1_global_topn_ctrl::{active_db}::{global_sel_factor}::{global_sel_group}",
                    help="Limit the plot to the highest-ranked factors or annotation groups; downloaded results remain complete."
                )
                global_min_box_samples = render_minimum_boxplot_samples(
                    key_prefix="s_boxplot",
                    container=col_g4,
                    database_name=active_db_key,
                )

                global_group_filter = render_grouping_annotation_filter(
                    list(results_dict.values()),
                    key_prefix=f"t1_group_filter::{active_db}",
                    factor_value=global_sel_factor,
                )
                cancer_col, fill_col = st.columns(2)

                has_cancer_annotation = any(
                    find_column(frame, "cancer") is not None for frame in results_dict.values()
                )
                if has_cancer_annotation:
                    global_cancer_scope = cancer_col.selectbox(
                        "Cancer status to keep",
                        options=["Both", "Cancer only", "Non-cancer only"],
                        index=0,
                        key=f"t1_cancer_scope::{active_db}",
                        help="Restrict plotted reference tracks by their cancer annotation without changing the completed enrichment calculation.",
                    )

                fill_categories = set()
                for fill_frame in results_dict.values():
                    filtered_frame = fill_frame
                    factor_column = find_column(filtered_frame, "Factor")
                    if (
                        factor_column
                        and global_sel_factor not in {"ALL Factors", "ATAC"}
                    ):
                        filtered_frame = filtered_frame[
                            filtered_frame[factor_column].astype(str) == global_sel_factor
                        ]
                    classification_column = find_column(filtered_frame, "classification")
                    if classification_column:
                        normalized_fill = filtered_frame[classification_column].astype("string").str.strip()
                        invalid_fill = normalized_fill.str.lower().isin(
                            {"", "none", "unknown", "nan", "na", "null", "-"}
                        )
                        normalized_fill = normalized_fill.mask(
                            invalid_fill | normalized_fill.isna(), "Unclassified"
                        )
                        fill_categories.update(normalized_fill.dropna().tolist())
                if fill_categories:
                    fill_options = sorted(fill_categories)
                    global_selected_fill_categories = fill_col.multiselect(
                        "Fill categories to keep",
                        options=fill_options,
                        default=fill_options,
                        key=f"t1_fill_categories::{active_db}::{global_sel_factor}",
                        help="Filter tracks by the classification used to fill sample points.",
                    )

                # If Dot Plot Matrix is active, expose the dot size metric globally as well
                if global_sel_group != "None (General Enrichment)" and global_sel_factor == "ALL Factors":
                    global_dot_size_metric = st.radio(
                        "Dot Size Represents:",
                        options=["Enrichment Score", "Number of Database Tracks"],
                        horizontal=True,
                        key="t1_global_dot_metric_ctrl",
                        help="Scale dots either by enrichment strength or by the number of contributing reference tracks.",
                    )

            else:
                # Non-ENCODE global control for number of factors
                all_candidate_labels = set()
                for f_df in results_dict.values():
                    col_map_temp = {c.lower(): c for c in f_df.columns}
                    chosen_label = 'track_name'
                    for cand in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                        if cand in col_map_temp:
                            chosen_label = col_map_temp[cand]
                            break
                    all_candidate_labels.update(f_df[chosen_label].dropna().astype(str).unique())

                total_nonencode_factors = max(1, len(all_candidate_labels))
                default_display_n = total_nonencode_factors if total_nonencode_factors <= 40 else min(25, total_nonencode_factors)

                col_top_ctrl, col_min_ctrl, _ = st.columns([1.5, 1.2, 1.3])
                global_top_n = col_top_ctrl.number_input(
                    "Top Factors to Display",
                    min_value=1,
                    max_value=total_nonencode_factors,
                    value=default_display_n,
                    step=5,
                    key="t1_global_nonencode_topn_ctrl",
                    help="Limit the plot to the highest-ranked labels; the complete result table is retained below.",
                )
                global_min_box_samples = render_minimum_boxplot_samples(
                    key_prefix="s_boxplot",
                    container=col_min_ctrl,
                    database_name=active_db_key,
                )

            plot_metric_s, metric_col = render_boxplot_controls(
                key_prefix="s_boxplot",
                metric_key="s_metric",
            )

            # -----------------------------------------------------------------
            # SAMPLE TABS (PER BED FILE)
            # -----------------------------------------------------------------
            combined_input_tables = []
            input_file_bytes = {file.name: file.getvalue() for file in uploaded_files}
            for input_name, input_frame in results_dict.items():
                annotated = input_frame.copy()
                annotated.insert(0, "Input_BED", input_name)
                combined_input_tables.append(annotated)
            sample_tabs = st.tabs([f"📄 {name}" for name in file_names])

            for tab_idx, fname in enumerate(file_names):
                with sample_tabs[tab_idx]:
                    try:
                        df_s = results_dict[fname].copy()

                        # ---------------------------------------------------------
                        # ENCODE VISUALIZATION PIPELINE
                        # ---------------------------------------------------------
                        if has_factor_metadata:
                            has_grouping = (global_sel_group != "None (General Enrichment)")
                            sel_group_col = global_sel_group if has_grouping else "Factor"

                            if 'Factor' in df_s.columns:
                                df_s['Factor'] = df_s['Factor'].astype(str).replace(r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna("Unannotated")
                            if has_grouping and sel_group_col in df_s.columns:
                                df_s[sel_group_col] = df_s[sel_group_col].astype(str).replace(r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna("Unannotated")

                            if global_sel_factor not in {"ALL Factors", "ATAC"} and 'Factor' in df_s.columns:
                                df_s = df_s[df_s['Factor'] == global_sel_factor].copy()

                            if global_group_filter and global_group_filter["values"]:
                                filter_column = find_column(
                                    df_s, str(global_group_filter["column"])
                                )
                                if filter_column:
                                    df_s = df_s[
                                        df_s[filter_column].astype("string").str.strip().isin(
                                            global_group_filter["values"]
                                        )
                                    ].copy()

                            cancer_column = find_column(df_s, "cancer")
                            if cancer_column and global_cancer_scope != "Both":
                                cancer_values = df_s[cancer_column].astype("string").str.strip().str.lower()
                                cancer_mask = cancer_values.isin(
                                    {"cancer", "yes", "true", "1", "tumor", "tumour"}
                                )
                                df_s = df_s[
                                    cancer_mask if global_cancer_scope == "Cancer only" else ~cancer_mask
                                ].copy()

                            classification_column = find_column(df_s, "classification")
                            if classification_column and global_selected_fill_categories is not None:
                                classification_values = df_s[classification_column].astype("string").str.strip()
                                invalid_classification = classification_values.str.lower().isin(
                                    {"", "none", "unknown", "nan", "na", "null", "-"}
                                )
                                classification_values = classification_values.mask(
                                    invalid_classification | classification_values.isna(), "Unclassified"
                                )
                                df_s = df_s[
                                    classification_values.isin(global_selected_fill_categories)
                                ].copy()

                            target_eval_col = sel_group_col if has_grouping else ('Factor' if 'Factor' in df_s.columns else 'track_name')
                            effective_min_samples = min_samp_s
                            is_dot_matrix = has_grouping and global_sel_factor == "ALL Factors"
                            if not is_dot_matrix and not is_single_observation_reference(active_db):
                                effective_min_samples = max(effective_min_samples, global_min_box_samples)
                            counts = df_s.groupby(target_eval_col, observed=True)['track_id'].transform('count')
                            df_s = df_s[counts >= effective_min_samples].copy()

                            if df_s.empty:
                                st.warning(f"⚠️ No tracks passed the minimum samples filter ({effective_min_samples}).")
                            else:
                                # CASE 1: No Grouping Annotation -> Standard Enrichment Box Plot
                                if not has_grouping:
                                    plot_label = 'Factor' if 'Factor' in df_s.columns else 'track_name'
                                    all_ranked_factors = (
                                        df_s.groupby(plot_label, observed=True)[metric_col]
                                        .median()
                                        .sort_values(ascending=False)
                                        .index.tolist()
                                    )

                                    ord_display = all_ranked_factors[:int(global_top_n)]
                                    df_plot = df_s[df_s[plot_label].isin(ord_display)].copy()

                                    df_plot[plot_label] = pd.Categorical(df_plot[plot_label], categories=ord_display, ordered=True)
                                    df_plot = df_plot.sort_values(plot_label)

                                    chart_height = categorical_plot_height(len(ord_display), has_legend=True)
                                    h_data = [c for c in ['Observed Hits', 'fisher_pvalue', 'FDR_qval', 'Ontology', 'Organ', 'broad_organ'] if c in df_plot.columns]

                                    fig = px.box(
                                        df_plot,
                                        x=metric_col,
                                        y=plot_label,
                                        color=plot_label,
                                        hover_data=h_data,
                                        template='simple_white',
                                        height=chart_height,
                                        points=False,
                                        color_discrete_sequence=px.colors.qualitative.Plotly
                                    )

                                    fig.update_traces(
                                        boxpoints=False,
                                        pointpos=0,
                                        jitter=0.25,
                                        marker=dict(size=4.5, opacity=0.75, line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                    )
                                    fig = add_bordered_boxplot_points(
                                        fig, df_plot, x=metric_col, y=plot_label,
                                        category_order=list(ord_display),
                                        force_bar=is_single_observation_reference(active_db),
                                        settings_key_prefix="s_boxplot",
                                    )

                                    for trace in fig.data:
                                        if hasattr(trace, 'line'):
                                            trace.line.width = 1.3

                                    # Top rank stays on top
                                    fig.update_layout(
                                        title=f"<b>Enrichment Profile ({plot_label.capitalize()})</b>",
                                        showlegend=True,
                                        yaxis={
                                            'categoryorder': 'array',
                                            'categoryarray': list(reversed(ord_display)),
                                            'showgrid': False,
                                            'showline': False
                                        },
                                        xaxis={'side': 'top', 'showgrid': True, 'gridcolor': "rgba(200, 200, 200, 0.4)", 'showline': False},
                                        margin=dict(l=150, t=80, b=20, r=20)
                                    )

                                    render_responsive_plotly_chart(
                                        fig, key=f"t1_box_nogroup_{tab_idx}", viewport_fraction=0.5
                                    )
                                    render_plotly_figure_downloads(
                                        fig,
                                        file_stem=f"PeakSig_{tab_idx + 1}_enrichment",
                                        key_prefix=f"t1_box_nogroup_{tab_idx}_download",
                                    )

                                # CASE 2: Grouping Annotation Selected + ALL Factors -> Dot Plot Matrix
                                elif has_grouping and (global_sel_factor == "ALL Factors"):
                                    agg_df = (
                                        df_s.groupby(['Factor', sel_group_col], observed=True)
                                        .agg(
                                            Median_Score=(metric_col, 'median'),
                                            Max_Score=(metric_col, 'max'),
                                            Track_Count=('track_id', 'count')
                                        )
                                        .reset_index()
                                    )

                                    ranked_factors = (
                                                df_s.groupby('Factor', observed=True)[metric_col]
                                        .median()
                                        .sort_values(ascending=False)
                                        .index.tolist()
                                    )

                                    display_factors = ranked_factors[:int(global_top_n)]
                                    agg_plot = agg_df[agg_df['Factor'].isin(display_factors)].copy()

                                    if global_dot_size_metric == "Enrichment Score":
                                        agg_plot['Plot_Size'] = agg_plot['Median_Score'].clip(lower=0.0) + 1.0
                                    else:
                                        agg_plot['Plot_Size'] = agg_plot['Track_Count'].astype(float)

                                    chart_height = categorical_plot_height(len(display_factors), minimum=340)

                                    fig = px.scatter(
                                        agg_plot,
                                        x=sel_group_col,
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
                                            sel_group_col: True,
                                            'Factor': True
                                        },
                                        template='simple_white',
                                        height=chart_height
                                    )

                                    # Top rank stays on top
                                    fig.update_layout(
                                        title=dict(text=f"<b>Enrichment Matrix: Factors vs. {sel_group_col}</b>", font=dict(size=15)),
                                        xaxis=dict(side='top', tickangle=-45, showgrid=True, gridcolor="rgba(200, 200, 200, 0.2)", title=dict(text=sel_group_col, font=dict(size=13))),
                                        yaxis={
                                            'categoryorder': 'array',
                                            'categoryarray': list(reversed(display_factors)),
                                            'showgrid': True,
                                            'gridcolor': "rgba(200, 200, 200, 0.2)",
                                            'title': dict(text="Factor", font=dict(size=13))
                                        },
                                        coloraxis_colorbar=dict(title=f"Median {plot_metric_s}"),
                                        margin=dict(l=150, t=110, b=30, r=30)
                                    )

                                    render_responsive_plotly_chart(fig, key=f"t1_matrix_canvas_{tab_idx}")
                                    render_plotly_figure_downloads(
                                        fig,
                                        file_stem=f"PeakSig_{tab_idx + 1}_factor_group_matrix",
                                        key_prefix=f"t1_matrix_canvas_{tab_idx}_download",
                                    )

                                # CASE 3: Single Factor Selected (or ATAC) + Grouping -> Group Box Plot
                                else:
                                    df_sub = df_s[df_s['Factor'] == global_sel_factor].copy() if not is_atac else df_s.copy()

                                    if df_sub.empty:
                                        st.warning(f"No tracks found for {global_sel_factor}.")
                                    else:
                                        ranked_groups = (
                                            df_sub.groupby(sel_group_col, observed=True)[metric_col]
                                            .median()
                                            .sort_values(ascending=False)
                                            .index.tolist()
                                        )

                                        display_groups = ranked_groups[:int(global_top_n)]
                                        df_sub_plot = df_sub[df_sub[sel_group_col].isin(display_groups)].copy()

                                        df_sub_plot[sel_group_col] = pd.Categorical(df_sub_plot[sel_group_col], categories=display_groups, ordered=True)
                                        df_sub_plot = df_sub_plot.sort_values(sel_group_col)

                                        chart_height = categorical_plot_height(len(display_groups), has_legend=True)
                                        h_data = [c for c in ['track_name', 'Observed Hits', 'fisher_pvalue', 'FDR_qval', 'Factor'] if c in df_sub_plot.columns]

                                        fig = px.box(
                                            df_sub_plot,
                                            x=metric_col,
                                            y=sel_group_col,
                                            color=sel_group_col,
                                            hover_data=h_data,
                                            template='simple_white',
                                            height=chart_height,
                                            points=False,
                                            color_discrete_sequence=px.colors.qualitative.Plotly
                                        )

                                        fig.update_traces(
                                            boxpoints=False,
                                            pointpos=0,
                                            jitter=0.25,
                                            marker=dict(size=4.5, opacity=0.75, line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                        )
                                        fig = add_bordered_boxplot_points(
                                            fig, df_sub_plot, x=metric_col, y=sel_group_col,
                                            category_order=list(display_groups),
                                            force_bar=is_single_observation_reference(active_db),
                                            settings_key_prefix="s_boxplot",
                                        )

                                        for trace in fig.data:
                                            if hasattr(trace, 'line'):
                                                trace.line.width = 1.3

                                        # Top rank stays on top
                                        fig.update_layout(
                                            title=dict(text=f"<b>{global_sel_factor} Enrichment across {sel_group_col}</b>", font=dict(size=15)),
                                            showlegend=True,
                                            xaxis=dict(side='top', showgrid=True, gridcolor="rgba(200, 200, 200, 0.4)", title=metric_col),
                                            yaxis={
                                                'categoryorder': 'array',
                                                'categoryarray': list(reversed(display_groups)),
                                                'showgrid': False,
                                                'title': sel_group_col
                                            },
                                            margin=dict(l=160, t=80, b=30, r=30)
                                        )

                                        render_responsive_plotly_chart(
                                            fig, key=f"t1_group_box_{tab_idx}", viewport_fraction=0.5
                                        )
                                        render_plotly_figure_downloads(
                                            fig,
                                            file_stem=f"PeakSig_{tab_idx + 1}_grouped_enrichment",
                                            key_prefix=f"t1_group_box_{tab_idx}_download",
                                        )

                        # ---------------------------------------------------------
                        # STANDARD NON-ENCODE REFERENCE DATABASES
                        # ---------------------------------------------------------
                        else:
                            col_map_s = {c.lower(): c for c in df_s.columns}
                            plot_label = 'track_name'
                            for candidate in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                                if candidate in col_map_s and not (df_s[col_map_s[candidate]].astype(str).isin(["None", "Unknown", "nan", "NaN", ""])).all():
                                    plot_label = col_map_s[candidate]
                                    break

                            df_s[plot_label] = df_s[plot_label].replace(r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True).fillna("Unannotated / Other")
                            stats_s = df_s.groupby(plot_label, observed=True)['track_id'].count()
                            effective_min_samples = min_samp_s
                            if not is_single_observation_reference(active_db):
                                effective_min_samples = max(effective_min_samples, global_min_box_samples)
                            df_filtered = df_s[
                                df_s[plot_label].isin(stats_s[stats_s >= effective_min_samples].index)
                            ].copy()

                            if df_filtered.empty:
                                st.warning(f"⚠️ No tracks passed the filter (Min Samples={effective_min_samples}).")
                            else:
                                all_ranked = df_filtered.groupby(plot_label, observed=True)[metric_col].median().sort_values(ascending=False).index.tolist()

                                ord_s = all_ranked[:int(global_top_n)]
                                df_filtered_plot = df_filtered[df_filtered[plot_label].isin(ord_s)].copy()

                                df_filtered_plot[plot_label] = pd.Categorical(df_filtered_plot[plot_label], categories=ord_s, ordered=True)
                                df_filtered_plot = df_filtered_plot.sort_values(plot_label)

                                max_tracks = df_filtered_plot.groupby(plot_label, observed=True)['track_id'].count().max()
                                is_agg = max_tracks > 1
                                chart_height = categorical_plot_height(len(ord_s), has_legend=bool(is_agg))
                                h_data = [c for c in ['Observed Hits', 'fisher_pvalue', 'FDR_qval'] if c in df_filtered_plot.columns]

                                if is_agg:
                                    fig = px.box(
                                        df_filtered_plot,
                                        x=metric_col,
                                        y=plot_label,
                                        color=plot_label,
                                        hover_data=h_data,
                                        template='simple_white',
                                        height=chart_height,
                                        points=False,
                                        color_discrete_sequence=px.colors.qualitative.Plotly
                                    )
                                    fig.update_traces(
                                        boxpoints=False,
                                        pointpos=0,
                                        jitter=0.25,
                                        marker=dict(size=4.5, opacity=0.75, line=dict(width=0.5, color='rgba(0,0,0,0.5)'))
                                    )
                                    fig = add_bordered_boxplot_points(
                                        fig, df_filtered_plot, x=metric_col, y=plot_label,
                                        category_order=list(ord_s),
                                        force_bar=is_single_observation_reference(active_db),
                                        settings_key_prefix="s_boxplot",
                                    )
                                else:
                                    fig = px.bar(
                                        df_filtered_plot,
                                        x=metric_col,
                                        y=plot_label,
                                        color=plot_label,
                                        hover_data=h_data,
                                        orientation='h',
                                        template='simple_white',
                                        height=chart_height,
                                        color_discrete_sequence=px.colors.qualitative.Plotly
                                    )
                                    for trace in fig.data:
                                        trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                        trace.marker.line.width = 1

                                fig.update_layout(
                                    showlegend=bool(is_agg),
                                    yaxis={
                                        'categoryorder': 'array',
                                        'categoryarray': list(reversed(ord_s)),
                                        'showgrid': False,
                                        'showline': False
                                    },
                                    xaxis={'side': 'top', 'showgrid': True, 'gridcolor': "rgba(200, 200, 200, 0.4)", 'showline': False},
                                    margin=dict(l=150, t=80, b=20, r=20)
                                )

                                render_responsive_plotly_chart(
                                    fig, key=f"t1_nonencode_plot_{tab_idx}", viewport_fraction=0.5
                                )
                                render_plotly_figure_downloads(
                                    fig,
                                    file_stem=f"PeakSig_{tab_idx + 1}_enrichment",
                                    key_prefix=f"t1_nonencode_plot_{tab_idx}_download",
                                )

                        render_reference_colocalization(
                            key_prefix=f"s_coloc_{tab_idx}",
                            current_input=fname,
                            input_files=input_file_bytes,
                            enrichment_results=results_dict,
                            active_database=active_db_key,
                            metric_column=metric_col,
                            enrichment_group_filter=global_group_filter,
                        )

                        # ---------------------------------------------------------
                        # RAW RESULTS TABLE (PLACED AT THE VERY END OF THE TAB)
                        # ---------------------------------------------------------
                        st.divider()
                        st.subheader(f"📋 Raw Global Enrichment Results: {fname}")
                        reference_table = build_enrichment_display_table(
                            build_enrichment_output(
                                df_s,
                                reference_database=active_db_key,
                            )
                        )
                        st.dataframe(
                            reference_table.sort_values(metric_col, ascending=False).head(1000).style.format(
                                enrichment_display_formatters(reference_table),
                                na_rep="-"
                            ),
                            use_container_width=True
                        )

                    except Exception as e:
                        import traceback
                        st.error(f"🚨 UI Crash for file {fname}")
                        st.code(traceback.format_exc())

            if combined_input_tables:
                _, combined_dl_col = st.columns([3, 1])
                combined_single = pd.concat(combined_input_tables, ignore_index=True, sort=False)
                combined_single = build_enrichment_output(
                    combined_single,
                    reference_database=active_db_key,
                )
                combined_dl_col.download_button(
                    "📥 Download all sample tables",
                    combined_single.to_csv(index=False).encode("utf-8"),
                    "PeakSig_All_Single_Sample_Tables.csv",
                    "text/csv",
                    key="t1_download_all_tables",
                    use_container_width=True,
                )
