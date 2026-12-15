# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import csv
import time
import subprocess
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy.stats import fisher_exact

from config import database_defaults, database_id, db_config
from peaksig.ui_databases import render_database_selector
from peaksig.usage_metrics import UsageRun
from utils import (
    build_enrichment_output,
    run_peaksig,
    add_fdr_qvalues,
    clean_gene_list,
    get_gtf_gene_index,
    load_database_mapping,
    merge_track_metadata,
)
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
    WORKFLOW_UPLOAD_STORE_KEY,
    persistent_file_uploader,
    render_boxplot_controls,
    render_minimum_boxplot_samples,
    render_plotly_figure_downloads,
    render_reference_filters,
)
from peaksig.example_workflows import (
    activate_example,
    example_text,
    render_example_banner,
    render_example_download,
)


def _read_gene_symbols(pasted, upload, label):
    """Combine explicitly supplied symbols without losing the first row of a plain list."""
    symbols = set(clean_gene_list(pasted))
    if upload is None:
        return symbols
    try:
        content = upload.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} gene file must be UTF-8 text.") from exc
    lines = [line for line in content.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return symbols
    rows = csv.reader(lines, delimiter="\t" if "\t" in lines[0] else ",")
    first = next(rows)
    header_names = {"symbol", "gene", "genes", "gene symbol", "hugo symbol", "hugo gene symbol"}
    symbol_column = next(
        (i for i, value in enumerate(first) if value.strip().lower().replace("_", " ") in header_names),
        None,
    )
    if symbol_column is None:
        symbol_column = 0
        symbols.update(clean_gene_list(first[0]))
    for row in rows:
        if len(row) > symbol_column:
            symbols.update(clean_gene_list(row[symbol_column]))
    return symbols


def _gene_regions_bed(gene_index, symbols, mode, up_bp, down_bp):
    rows = []
    for sym in symbols:
        gene = gene_index[sym]
        start, end = gene["start"], gene["end"]
        if mode == "Promoter Only (TSS)":
            start = end = start if gene["strand"] == "+" else end
        left, right = (up_bp, down_bp) if gene["strand"] == "+" else (down_bp, up_bp)
        rows.append((gene["chrom"], max(0, start - left), end + right, sym))
    return "".join(f"{chrom}\t{start}\t{end}\t{sym}\n" for chrom, start, end, sym in sorted(rows))


# =========================================================================
# --- TAB 5: TARGET LOCI ENRICHMENT & GENE FILTERING ---
# =========================================================================
def render_tab5(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🎯 Gene-Centric Enrichment")
            st.info(
                "Convert a gene list into genomic regions and compare those regions with epigenetic references."
            )

        upload_counter = st.session_state.setdefault("t5_uploader_counter", 0)
        gene_upload_key_t5 = f"t5_gene_file_{upload_counter}"
        background_upload_key_t5 = f"t5_background_file_{upload_counter}"
        upload_store = st.session_state.setdefault(WORKFLOW_UPLOAD_STORE_KEY, {})

        def reset_gene_centric_analysis():
            upload_store.pop(gene_upload_key_t5, None)
            upload_store.pop(background_upload_key_t5, None)
            for state_key in list(st.session_state):
                if state_key.startswith('t5_') or state_key.startswith(('btn_run_t5_', 'dl_t5_')):
                    st.session_state.pop(state_key, None)
            st.session_state['t5_uploader_counter'] = upload_counter + 1
            st.session_state['tab5_executed'] = False
            if 'download_archive' in st.session_state and 'tab5' in st.session_state['download_archive']:
                st.session_state['download_archive']['tab5'] = {"table": None, "plot": None}

        # --- 1. TARGET INPUT & REFERENCE SETTINGS ---
        input_col, reference_col = st.columns([2, 1], vertical_alignment="top")
        with input_col:
            with st.container(border=True):
                gene_title_col, example_col, download_col = st.columns(
                    [2.5, 1, 1.15], vertical_alignment="center"
                )
                gene_title_col.markdown("#### Gene input")
                example_col.button(
                    "🧪 Run example",
                    key="t5_example_btn",
                    width="stretch",
                    on_click=activate_example,
                    args=("gene_ne50",),
                    kwargs={
                        "description_key": "t5_example_id",
                        "state_values": {
                            "t5_gene_text": example_text("gene_ne50"),
                            "t5_background_text": "",
                            "t5_uploader_counter": upload_counter + 1,
                            "t5_db_choice_context": "All",
                            "t5_db_choice_assay": "All",
                            "t5_db_choice": "ENCODE Histone",
                            "t5_factor::ENCODE HISTONE": "H3K27ac",
                            "t5_group::ENCODE HISTONE::H3K27ac": "broad_organ",
                            "t5_beds_ready": False,
                            "tab5_executed": False,
                        },
                        "clear_keys": ("t5_res",),
                        "clear_prefixes": ("t5_factor::", "t5_group::"),
                        "clear_upload_keys": (gene_upload_key_t5, background_upload_key_t5),
                        "pending_keys": ("t5_example_pending_run",),
                        "highlight_keys": (
                            "t5_gene_text",
                            "t5_db_choice_context",
                            "t5_db_choice_assay",
                            "t5_db_choice",
                            "t5_factor::ENCODE HISTONE",
                            "t5_group::ENCODE HISTONE::H3K27ac",
                        ),
                    },
                )
                with download_col:
                    render_example_download("gene_ne50")
                target_col, background_col = st.columns(2, vertical_alignment="top")
                with target_col:
                    st.markdown("**Target genes**")
                    paste_tab, upload_tab = st.tabs(["Paste gene symbols", "Upload a gene list"])
                    with paste_tab:
                        gene_input = st.text_area(
                            "Paste Target Gene List",
                            height=110,
                            key="t5_gene_text",
                            placeholder="One gene symbol per line, or comma-separated",
                        )
                    with upload_tab:
                        gene_file = persistent_file_uploader(
                            "Upload Target Gene List",
                            type=["txt", "csv", "tsv"],
                            key=gene_upload_key_t5,
                            on_change=upload_store.pop,
                            args=(gene_upload_key_t5, None),
                        )
                    cleaned_genes = clean_gene_list(gene_input)
                    if cleaned_genes:
                        st.caption(f"{len(cleaned_genes):,} unique target symbols entered.")
                with background_col:
                    st.markdown("**Background genes (optional)**")
                    paste_bg_tab, upload_bg_tab = st.tabs(["Paste gene symbols", "Upload a gene list"])
                    with paste_bg_tab:
                        background_input = st.text_area(
                            "Paste Background Gene List",
                            height=110,
                            key="t5_background_text",
                            placeholder="One gene symbol per line, or comma-separated",
                        )
                    with upload_bg_tab:
                        background_file = persistent_file_uploader(
                            "Upload Background Gene List",
                            type=["txt", "csv", "tsv"],
                            key=background_upload_key_t5,
                            on_change=upload_store.pop,
                            args=(background_upload_key_t5, None),
                        )
                        if background_file is not None and st.session_state.get(background_upload_key_t5) is None:
                            st.button(
                                "Remove restored background file",
                                key="btn_t5_remove_background_upload",
                                on_click=upload_store.pop,
                                args=(background_upload_key_t5, None),
                            )
                    st.caption("Leave blank to use all other GENCODE genes.")

                with st.expander("BED Generation", expanded=False):
                    bed_col1, bed_col2, bed_col3 = st.columns(3)
                    mode = bed_col1.selectbox(
                        "Region definition",
                        ["Promoter Only (TSS)", "Full Gene Body"],
                        key="t5_mode",
                        help="Promoter Only centers on the TSS. Full Gene Body covers the gene plus flanks.",
                    )
                    up_bp = bed_col2.number_input(
                        "Upstream (bp)", value=1500, step=100, key="t5_up_bp",
                        help="Number of bases to include upstream of the TSS or gene boundary."
                    )
                    down_bp = bed_col3.number_input(
                        "Downstream (bp)", value=500, step=100, key="t5_down_bp",
                        help="Number of bases to include downstream of the TSS or gene boundary."
                    )
                run_col_t5, reset_col_t5 = st.columns(2)
                submit_enrichment_t5 = run_col_t5.button(
                    "🚀 Run Analysis",
                    key="btn_run_t5_enrich",
                    type="primary",
                    width="stretch",
                    help="Generate target and background BED regions and run PeakSig enrichment in one step.",
                )
                reset_col_t5.button(
                    "🗑️ Reset",
                    key="btn_reset_t5",
                    width="stretch",
                    on_click=reset_gene_centric_analysis,
                )
                bed_download_host_t5 = st.container()
            render_example_banner("t5_example_id")

        with reference_col:
            with st.container(border=True):
                st.markdown("#### Reference collection")
                sel_db_t5 = render_database_selector(
                    "Reference database",
                    key="t5_db_choice",
                    database_config=db_config,
                )
                min_db_peaks_t5, min_ref_samples_t5 = render_reference_filters(
                    key_prefix="t5_reference",
                    database_name=sel_db_t5,
                )

        # Coordinate generation and enrichment run as one action.
        generation_ready_t5 = False
        usage_run_t5 = None
        run_enrichment_t5 = st.session_state.pop("t5_example_pending_run", False) or submit_enrichment_t5
        if run_enrichment_t5:
            st.session_state['t5_beds_ready'] = False
            st.session_state['tab5_executed'] = False
            for key in ("t5_res", "t5_target_data", "t5_bg_data", "t5_gene_set_summary"):
                st.session_state.pop(key, None)
            pbar_gen = None
            try:
                target_symbols = _read_gene_symbols(gene_input, gene_file, "Target")
                custom_background = bool(background_input.strip() or background_file is not None)
                background_symbols = _read_gene_symbols(background_input, background_file, "Background")
                if not target_symbols:
                    st.warning("Please provide target genes to run the analysis.")
                elif custom_background and not background_symbols:
                    st.error("The custom background contains no gene symbols. Enter a list or clear the background to use the default.")
                else:
                    usage_run_t5 = UsageRun("gene_centric")
                    pbar_gen = st.progress(0, text="Fetching gene coordinates from GENCODE database...")
                    gene_idx = get_gtf_gene_index()
                    if not gene_idx:
                        raise ValueError(
                            "The bundled GENCODE gene-coordinate index is unavailable. "
                            "Run `scripts/check_installation.py` to validate this PeakSig copy."
                        )
                    pbar_gen.progress(40, text="Resolving target and background loci...")
                    matched_target = target_symbols & gene_idx.keys()
                    if not matched_target:
                        raise ValueError("None of the provided target genes matched GENCODE.")
                    if len(matched_target) != len(target_symbols):
                        st.warning(f"{len(target_symbols) - len(matched_target):,} target symbols did not match GENCODE.")

                    if custom_background:
                        matched_background = background_symbols & gene_idx.keys()
                        unmatched_count = len(background_symbols) - len(matched_background)
                        shared_count = len(matched_background & matched_target)
                        if unmatched_count:
                            st.warning(f"Background symbols not found in GENCODE: {unmatched_count:,}.")
                        if shared_count:
                            st.warning(f"Target genes excluded from the custom background: {shared_count:,}.")
                        matched_background -= matched_target
                        if not matched_background:
                            raise ValueError(
                                "No usable genes remain in the custom background. Provide GENCODE gene "
                                "symbols that are not in the target list, or clear the background to use the default."
                            )
                    else:
                        matched_background = gene_idx.keys() - matched_target
                        if not matched_background:
                            raise ValueError("No GENCODE genes remain outside the target list for the default background.")

                    pbar_gen.progress(75, text="Building target and background BED files...")
                    target_bed = _gene_regions_bed(gene_idx, matched_target, mode, up_bp, down_bp)
                    background_bed = _gene_regions_bed(gene_idx, matched_background, mode, up_bp, down_bp)
                    background_label = "supplied list" if custom_background else "all other GENCODE genes"
                    st.session_state['t5_target_data'] = target_bed
                    st.session_state['t5_bg_data'] = background_bed
                    st.session_state['t5_gene_set_summary'] = (
                        f"Target: {len(matched_target):,} genes · "
                        f"Background: {len(matched_background):,} genes ({background_label})"
                    )
                    st.session_state['t5_beds_ready'] = True
                    generation_ready_t5 = True
            except ValueError as e:
                if usage_run_t5 is not None:
                    usage_run_t5.fail(e)
                st.error(str(e))
            except Exception as e:
                if usage_run_t5 is not None:
                    usage_run_t5.fail(e)
                st.error(f"Generation Error: {e}")
            finally:
                if pbar_gen is not None:
                    pbar_gen.empty()

        # Immediately show download buttons if BEDs are ready in memory
        if st.session_state.get('t5_beds_ready'):
            if summary := st.session_state.get('t5_gene_set_summary'):
                bed_download_host_t5.caption(summary)
            target_download, bg_download = bed_download_host_t5.columns(2)
            if st.session_state.get('t5_target_data'):
                target_download.download_button(
                    "💾 Download Generated Target BED",
                    st.session_state['t5_target_data'],
                    "target_regions.bed",
                    key="dl_t5_target",
                    on_click="ignore",
                )
            if st.session_state.get('t5_bg_data'):
                bg_download.download_button(
                    "💾 Download Generated Background BED",
                    st.session_state['t5_bg_data'],
                    "background_regions.bed",
                    key="dl_t5_background",
                    on_click="ignore",
                )

        # Continue directly into PeakSig after successful BED generation.
        if generation_ready_t5 and usage_run_t5 is not None:
            if not st.session_state.get('t5_beds_ready') or not st.session_state.get('t5_target_data'):
                usage_run_t5.finish(succeeded=False)
                st.error("🚨 Please generate the BED files using the button above before running the analysis!")
            else:
                try:
                    start_time_t5 = time.time()
                    pbar_run = st.progress(0, text="Initializing Pipeline...")

                    bytes_a = st.session_state['t5_target_data'].encode('utf-8')
                    bytes_b = st.session_state['t5_bg_data'].encode('utf-8')
                    db_path = db_config[sel_db_t5]["path"]

                    pbar_run.progress(20, text=f"Scoring Target Regions against {sel_db_t5}...")
                    ra5 = run_peaksig(db_path, bytes_a, pbar=pbar_run)

                    pbar_run.progress(55, text=f"Scoring Background Regions against {sel_db_t5}...")
                    rb5 = run_peaksig(db_path, bytes_b, pbar=pbar_run)

                    if 'track_bins_total' in ra5.columns:
                        ra5 = ra5[ra5['track_bins_total'] >= min_db_peaks_t5].copy()
                    if 'track_bins_total' in rb5.columns:
                        rb5 = rb5[rb5['track_bins_total'] >= min_db_peaks_t5].copy()

                    pbar_run.progress(85, text="Calculating Fisher's Exact Tests and Odds Ratios...")
                    ra5.set_index('track_id', inplace=True)
                    rb5.set_index('track_id', inplace=True)
                    m_df = load_database_mapping(db_config[sel_db_t5]["map"])

                    df5 = ra5[['track_name', 'exact_overlap_query_peaks', 'giggle_score', 'query_peaks_total']].join(
                        rb5[['exact_overlap_query_peaks', 'query_peaks_total']], lsuffix='_a', rsuffix='_b', how='inner'
                    )
                    df5_annotated = merge_track_metadata(df5.reset_index(), m_df)
                    label_col_t5 = find_column(df5_annotated, "Factor")
                    if label_col_t5 is None:
                        for candidate in ['cell_type', 'cell_line', 'ontology', 'tissue', 'track_name']:
                            label_col_t5 = find_column(df5_annotated, candidate)
                            if label_col_t5 is not None:
                                break
                    if label_col_t5 is not None and min_ref_samples_t5 > 1:
                        label_counts_t5 = df5_annotated.groupby(label_col_t5)['track_id'].transform('count')
                        df5_annotated = df5_annotated[label_counts_t5 >= min_ref_samples_t5].copy()
                    df5 = df5_annotated.set_index('track_id')

                    df5['a_hit'] = df5['exact_overlap_query_peaks_a'].fillna(0).astype(int)
                    df5['b_hit'] = df5['exact_overlap_query_peaks_b'].fillna(0).astype(int)
                    df5['n_total_a'] = df5['query_peaks_total_a'].fillna(1).astype(int)
                    df5['n_total_b'] = df5['query_peaks_total_b'].fillna(1).astype(int)
                    if df5.empty:
                        pbar_run.empty()
                        st.warning("No reference tracks passed the selected collection filters.")
                        usage_run_t5.finish(succeeded=True)
                        return

                    def fast_fisher(a_h, b_h, n_a, n_b):
                        try:
                            if a_h == 0 and b_h == 0:
                                return 1.0, 1.0, 1.0, 0.0, 0.0

                            odds, p = fisher_exact([[a_h, max(0, n_a - a_h)], [b_h, max(0, n_b - b_h)]])
                            math_dens_a, math_dens_b = (a_h + 0.5) / n_a, (b_h + 0.5) / n_b
                            true_dens_a, true_dens_b = a_h / n_a, b_h / n_b
                            return odds, math_dens_a / math_dens_b, p, true_dens_a * 100, true_dens_b * 100
                        except Exception:
                            return 1.0, 1.0, 1.0, 0.0, 0.0

                    results = [
                        fast_fisher(a, b, n_a, n_b)
                        for a, b, n_a, n_b in zip(df5['a_hit'], df5['b_hit'], df5['n_total_a'], df5['n_total_b'])
                    ]

                    df5['OR'], density_ratio, df5['Pval'], df5['Density_A (%)'], df5['Density_B (%)'] = zip(*results)
                    df5['Log2OR'] = np.log2(np.array(density_ratio, dtype=float))
                    df5 = add_fdr_qvalues(df5, pval_col='Pval')

                    st.session_state['n_total_a_t5'] = int(df5['n_total_a'].iloc[0]) if not df5.empty else 0
                    st.session_state['n_total_b_t5'] = int(df5['n_total_b'].iloc[0]) if not df5.empty else 0
                    result_table_t5 = df5.reset_index()
                    st.session_state['t5_res'] = result_table_t5
                    st.session_state['t5_active_db'] = sel_db_t5
                    st.session_state['tab5_executed'] = True
                    st.session_state['t5_run_time'] = time.time() - start_time_t5
                    st.session_state['download_archive']["tab5"]["table"] = result_table_t5.copy()

                    pbar_run.progress(100, text="Finalizing results...")
                    pbar_run.empty()
                    usage_run_t5.finish(succeeded=True)

                except subprocess.CalledProcessError as e:
                    usage_run_t5.fail(e)
                    st.error(f"🚨 Rust Backend Crashed!\n\n**Error Code:** {e.returncode}\n**Details:** {e.stderr}")
                except Exception as e:
                    usage_run_t5.fail(e)
                    st.error(f"UI/Python Error: {e}")

        # --- 4. RESULTS DISPLAY ---
        if st.session_state.get('tab5_executed') and 't5_res' in st.session_state:
            try:
                st.divider()
                complete_df_res = st.session_state['t5_res'].copy()
                df_res = complete_df_res.copy()
                n_a_head = st.session_state.get('n_total_a_t5', 0)
                n_b_head = st.session_state.get('n_total_b_t5', 0)
                st.info(f"Execution Time: {st.session_state.get('t5_run_time', 0.0):.2f} seconds")

                active_db_t5 = st.session_state.get('t5_active_db', sel_db_t5)
                active_db_key_t5 = str(active_db_t5).upper()

                st.subheader("Refine factor and sample annotations")

                factor_col_t5 = find_column(df_res, "Factor")
                factor_values_t5 = []
                if factor_col_t5:
                    factor_values_t5 = sorted(
                        value for value in df_res[factor_col_t5].dropna().astype(str).str.strip().unique()
                        if value.lower() not in {"", "none", "unknown", "nan", "na", "null", "-", "unannotated"}
                    )
                has_factor_metadata_t5 = bool(factor_col_t5 and factor_values_t5)

                selected_factor_t5 = "ALL Factors"
                selected_group_t5 = "None (General Enrichment)"
                group_filter_t5 = None
                cancer_scope_t5 = "Both"
                selected_fill_t5 = None

                if has_factor_metadata_t5:
                    grouping_options_t5 = ["None (General Enrichment)"] + available_grouping_columns(df_res)
                    factor_options_t5 = ["ALL Factors"] + factor_values_t5
                    active_db_id_t5 = database_id(active_db_key_t5) or ""
                    active_defaults_t5 = database_defaults(active_db_key_t5)
                    is_sclc_t5 = active_db_id_t5 == "sclc_cell_line"
                    is_cistrome_accessibility_t5 = (
                        active_db_id_t5 == "cistrome_chromatin_accessibility"
                    )

                    main_col1, main_col2, main_col3, main_col4 = st.columns([1.5, 1.5, 1.2, 1.1])
                    selected_factor_t5 = main_col1.selectbox(
                        "Target Factor",
                        factor_options_t5,
                        index=(
                            factor_options_t5.index(active_defaults_t5.get("target_factor"))
                            if active_defaults_t5.get("target_factor") in factor_options_t5
                            else 0
                        ),
                        key=f"t5_factor::{active_db_key_t5}::cistrome_defaults_v1",
                        help="Restrict the plot to one assay or factor, or retain all factors.",
                    )
                    broad_organ_option_t5 = next(
                        (option for option in grouping_options_t5 if str(option).lower() == "broad_organ"),
                        None,
                    )
                    organ_option_t5 = next(
                        (option for option in grouping_options_t5 if str(option).lower() == "organ"),
                        None,
                    )
                    configured_group_t5 = active_defaults_t5.get("grouping_annotation")
                    if configured_group_t5 in grouping_options_t5:
                        default_group_index_t5 = grouping_options_t5.index(configured_group_t5)
                    elif (
                        "ENCODE" in active_db_key_t5
                        and selected_factor_t5 != "ALL Factors"
                        and broad_organ_option_t5 is not None
                    ):
                        default_group_index_t5 = grouping_options_t5.index(broad_organ_option_t5)
                    else:
                        default_group_index_t5 = 0
                    selected_group_t5 = main_col2.selectbox(
                        "Grouping Annotation",
                        grouping_options_t5,
                        index=default_group_index_t5,
                        key=f"t5_group::{active_db_key_t5}::{selected_factor_t5}",
                        help="Choose the annotation used to combine reference tracks into plot rows.",
                    )

                    displayed_count_t5 = len(factor_values_t5)
                    if selected_group_t5 != "None (General Enrichment)":
                        displayed_count_t5 = count_grouping_values(
                            [df_res],
                            selected_group_t5,
                            factor_value=None if selected_factor_t5 == "ALL Factors" else selected_factor_t5,
                        )
                    displayed_count_t5 = max(1, displayed_count_t5)
                    top_n_t5 = main_col3.number_input(
                        "Top Factors/Groups",
                        min_value=1,
                        max_value=displayed_count_t5,
                        value=min(25, displayed_count_t5),
                        step=1,
                        key=f"t5_top_n::{active_db_key_t5}::{selected_factor_t5}::{selected_group_t5}",
                        help="Maximum number of the highest-ranking factors or annotation groups to display.",
                    )
                    min_box_samples_t5 = render_minimum_boxplot_samples(
                        key_prefix="t5_boxplot",
                        container=main_col4,
                        database_name=active_db_key_t5,
                    )

                    group_filter_t5 = render_grouping_annotation_filter(
                        df_res,
                        key_prefix=f"t5_group_filter::{active_db_key_t5}",
                        factor_value=selected_factor_t5,
                    )
                    cancer_col_t5, fill_col_t5 = st.columns(2)

                    cancer_column_t5 = find_column(df_res, "cancer")
                    if cancer_column_t5:
                        cancer_scope_t5 = cancer_col_t5.selectbox(
                            "Cancer status to keep",
                            ["Both", "Cancer only", "Non-cancer only"],
                            index=0,
                            key=f"t5_cancer_scope::{active_db_key_t5}",
                            help="Limit plotted reference tracks to cancer, non-cancer, or both.",
                        )

                    classification_column_t5 = find_column(df_res, "classification")
                    if classification_column_t5:
                        classification_values_t5 = df_res[classification_column_t5].astype("string").str.strip()
                        invalid_classification_t5 = classification_values_t5.str.lower().isin(
                            {"", "none", "unknown", "nan", "na", "null", "-"}
                        )
                        classification_values_t5 = classification_values_t5.mask(
                            invalid_classification_t5 | classification_values_t5.isna(), "Unclassified"
                        )
                        fill_options_t5 = sorted(classification_values_t5.dropna().unique().tolist())
                        selected_fill_t5 = fill_col_t5.multiselect(
                            "Fill categories to keep",
                            fill_options_t5,
                            default=fill_options_t5,
                            key=f"t5_fill_categories::{active_db_key_t5}::{selected_factor_t5}",
                            help="Keep selected sample classifications used for point fill colors.",
                        )
                else:
                    col_map_t5 = {c.lower(): c for c in df_res.columns}
                    plot_label5 = 'track_name'
                    for candidate in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                        if candidate in col_map_t5:
                            plot_label5 = col_map_t5[candidate]
                            break
                    displayed_count_t5 = max(1, int(df_res[plot_label5].nunique(dropna=True)))
                    top_col_t5, min_col_t5, _ = st.columns([1.5, 1.1, 2.2])
                    top_n_t5 = top_col_t5.number_input(
                        "Top Factors/Groups",
                        min_value=1,
                        max_value=displayed_count_t5,
                        value=min(25, displayed_count_t5),
                        step=1,
                        key=f"t5_top_n::{active_db_key_t5}",
                        help="Maximum number of the highest-ranking factors or labels to display.",
                    )
                    min_box_samples_t5 = render_minimum_boxplot_samples(
                        key_prefix="t5_boxplot",
                        container=min_col_t5,
                        database_name=active_db_key_t5,
                    )

                plot_metric_t5, metric_col_t5 = render_boxplot_controls(
                    key_prefix="t5_boxplot",
                    metric_key="t5_plot_metric",
                )

                if has_factor_metadata_t5:
                    df_res[factor_col_t5] = (
                        df_res[factor_col_t5].astype("string").str.strip()
                        .replace(r"(?i)^\s*(none|unknown|nan|na|null|-|)\s*$", np.nan, regex=True)
                        .fillna("Unannotated")
                    )
                    if selected_factor_t5 != "ALL Factors":
                        df_res = df_res[df_res[factor_col_t5] == selected_factor_t5].copy()

                    has_grouping_t5 = selected_group_t5 != "None (General Enrichment)"
                    plot_label5 = selected_group_t5 if has_grouping_t5 else factor_col_t5
                    if has_grouping_t5:
                        actual_group_t5 = find_column(df_res, selected_group_t5)
                        if actual_group_t5:
                            plot_label5 = actual_group_t5
                            df_res[plot_label5] = (
                                df_res[plot_label5].astype("string").str.strip()
                                .replace(r"(?i)^\s*(none|unknown|nan|na|null|-|)\s*$", np.nan, regex=True)
                                .fillna("Unannotated")
                            )

                    if group_filter_t5 and group_filter_t5["values"]:
                        filter_column_t5 = find_column(
                            df_res, str(group_filter_t5["column"])
                        )
                        if filter_column_t5:
                            df_res = df_res[
                                df_res[filter_column_t5].astype("string").str.strip().isin(
                                    group_filter_t5["values"]
                                )
                            ].copy()

                    cancer_column_t5 = find_column(df_res, "cancer")
                    if cancer_column_t5 and cancer_scope_t5 != "Both":
                        cancer_values_t5 = df_res[cancer_column_t5].astype("string").str.strip().str.lower()
                        cancer_mask_t5 = cancer_values_t5.isin(
                            {"cancer", "yes", "true", "1", "tumor", "tumour"}
                        )
                        df_res = df_res[
                            cancer_mask_t5 if cancer_scope_t5 == "Cancer only" else ~cancer_mask_t5
                        ].copy()

                    classification_column_t5 = find_column(df_res, "classification")
                    if classification_column_t5 and selected_fill_t5 is not None:
                        classification_values_t5 = df_res[classification_column_t5].astype("string").str.strip()
                        invalid_classification_t5 = classification_values_t5.str.lower().isin(
                            {"", "none", "unknown", "nan", "na", "null", "-"}
                        )
                        classification_values_t5 = classification_values_t5.mask(
                            invalid_classification_t5 | classification_values_t5.isna(), "Unclassified"
                        )
                        df_res = df_res[classification_values_t5.isin(selected_fill_t5)].copy()

                if df_res.empty:
                    st.warning("No tracks remain after the factor/annotation filters.")
                else:
                    counts_t5 = df_res.groupby(plot_label5, observed=True)["track_id"].transform("count")
                    plot_df = df_res[counts_t5 >= int(min_box_samples_t5)].copy()

                    ranked_t5 = (
                        plot_df.groupby(plot_label5, observed=True)[metric_col_t5]
                        .median()
                        .sort_values(ascending=False)
                    )
                    rank_ord = ranked_t5.head(int(top_n_t5)).index.tolist()
                    plot_df = plot_df[plot_df[plot_label5].isin(rank_ord)].copy()

                    if plot_df.empty:
                        st.warning(
                            f"No plotted rows have at least {int(min_box_samples_t5)} contributing samples."
                        )
                    else:
                        st.subheader(f"📊 Enrichment Profile by {plot_label5}")
                        h_data5 = [
                            column for column in
                            ['giggle_score', 'Log2OR', 'a_hit', 'Density_A (%)', 'b_hit', 'Density_B (%)', 'Pval', 'FDR_qval']
                            if column in plot_df.columns
                        ]
                        for column in ['Ontology', 'Tissue', 'Factor', 'Cell_Type', 'classification', 'cancer']:
                            actual_column = find_column(plot_df, column)
                            if actual_column and actual_column != plot_label5 and actual_column not in h_data5:
                                h_data5.append(actual_column)

                        is_single_track_t5 = is_single_observation_reference(active_db_t5)
                        max_tracks_t5 = plot_df.groupby(plot_label5, observed=True).size().max()
                        is_agg_t5 = max_tracks_t5 > 1 and not is_single_track_t5
                        chart_height_t5 = categorical_plot_height(len(rank_ord), has_legend=bool(is_agg_t5))

                        if is_agg_t5:
                            fig = px.box(
                                plot_df,
                                x=metric_col_t5,
                                y=plot_label5,
                                color=plot_label5,
                                category_orders={plot_label5: rank_ord},
                                hover_data=h_data5,
                                template='simple_white',
                                height=chart_height_t5,
                                points=False,
                                color_discrete_sequence=px.colors.qualitative.Plotly,
                            )
                            fig = add_bordered_boxplot_points(
                                fig,
                                plot_df,
                                x=metric_col_t5,
                                y=plot_label5,
                                category_order=rank_ord,
                                force_bar=is_single_track_t5,
                                settings_key_prefix="t5_boxplot",
                            )
                        else:
                            fig = px.bar(
                                plot_df,
                                x=metric_col_t5,
                                y=plot_label5,
                                color=plot_label5,
                                category_orders={plot_label5: rank_ord},
                                hover_data=h_data5,
                                orientation='h',
                                template='simple_white',
                                height=chart_height_t5,
                                color_discrete_sequence=px.colors.qualitative.Plotly,
                            )
                            for trace in fig.data:
                                trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                trace.marker.line.width = 1

                        if metric_col_t5 == "Log2OR":
                            fig.add_vline(x=0, line_dash="dash", line_color="red", line_width=2)

                        fig.update_layout(
                            showlegend=is_agg_t5,
                            bargap=0.45,
                            yaxis={
                                'categoryorder': 'array',
                                'categoryarray': list(reversed(rank_ord)),
                                'showgrid': False,
                                'showline': False,
                            },
                            xaxis={
                                'title': plot_metric_t5,
                                'side': 'top',
                                'showgrid': True,
                                'gridwidth': 1,
                                'gridcolor': "rgba(200, 200, 200, 0.4)",
                                'showline': False,
                                'zeroline': False,
                            },
                            font=dict(size=18),
                            margin=dict(l=150, t=80, b=20, r=20),
                        )
                        fig.update_xaxes(tickfont=dict(size=17), title_font=dict(size=19))
                        fig.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))

                        if len(rank_ord) < 60:
                            for row_index in range(len(rank_ord) - 1):
                                fig.add_hline(
                                    y=row_index + 0.5,
                                    line_width=1,
                                    line_color="rgba(128, 128, 128, 0.14)",
                                    layer="below",
                                )
                        for row_index in range(0, len(rank_ord), 2):
                            fig.add_hrect(
                                y0=row_index - 0.5,
                                y1=row_index + 0.5,
                                fillcolor="rgba(128, 128, 128, 0.03)",
                                layer="below",
                                line_width=0,
                            )

                        st.session_state['download_archive']["tab5"]["plot"] = fig
                        render_responsive_plotly_chart(
                            fig, key="t5_global_enrichment_plot", viewport_fraction=0.5
                        )
                        render_plotly_figure_downloads(
                            fig,
                            file_stem="PeakSig_Gene_Centric_Enrichment",
                            key_prefix="t5_enrichment_download",
                        )

                st.divider()
                st.subheader(
                    f"📋 Enrichment Statistics (Total Target: {n_a_head} | Total Background: {n_b_head})"
                )
                _, all_gene_tables_col = st.columns([3, 1])
                combined_gene = complete_df_res.copy()
                combined_gene.insert(0, "Input_or_Group", "Target genes vs background genes")
                combined_gene = build_enrichment_output(
                    combined_gene,
                    reference_database=sel_db_t5,
                )
                all_gene_tables_col.download_button(
                    "📥 Download complete enrichment table",
                    combined_gene.to_csv(index=False).encode("utf-8"),
                    "PeakSig_Gene_Filtering_Complete_Table.csv",
                    "text/csv",
                    key="t5_download_complete_table",
                    width="stretch",
                )

                table_columns_t5 = [
                    column for column in
                    [
                        plot_label5,
                        'track_name',
                        'giggle_score',
                        'a_hit',
                        'Density_A (%)',
                        'b_hit',
                        'Density_B (%)',
                        'OR',
                        'Log2OR',
                        'Pval',
                        'FDR_qval',
                    ]
                    if column in df_res.columns
                ]
                table_columns_t5 = list(dict.fromkeys(table_columns_t5))
                table_df_t5 = df_res[table_columns_t5].copy()
                table_df_t5 = table_df_t5.sort_values(metric_col_t5, ascending=False)
                st.dataframe(
                    table_df_t5.style.format({
                        'giggle_score': '{:.3f}',
                        'OR': '{:.4f}',
                        'Pval': '{:.2e}',
                        'FDR_qval': '{:.2e}',
                        'Log2OR': '{:.4f}',
                        'Density_A (%)': '{:.2f}%',
                        'Density_B (%)': '{:.2f}%',
                    }),
                    width="stretch",
                )

            except Exception as e:
                import traceback
                st.error("🚨 CRITICAL UI CRASH IN RESULTS DISPLAY 🚨")
                st.code(traceback.format_exc())
