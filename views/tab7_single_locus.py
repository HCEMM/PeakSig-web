# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import time
import re
import subprocess
import pandas as pd
import streamlit as st
import plotly.express as px

from config import db_config
from peaksig.ui_databases import render_database_selector
from peaksig.usage_metrics import UsageRun
from peaksig.ui_grouping import (
    categorical_plot_height,
    find_column,
    is_single_observation_reference,
    render_factor_grouping_controls,
    render_responsive_plotly_chart,
)
from peaksig.ui_shell import render_plotly_figure_downloads, render_reference_filters
from peaksig.example_workflows import (
    activate_example,
    example_text,
    render_example_banner,
    render_example_download,
)
from utils import run_peaksig, load_database_mapping, merge_track_metadata, get_gtf_gene_index


INVALID_ANNOTATIONS = {"", "none", "unknown", "nan", "na", "null", "-"}
CANCER_VALUES = {"cancer", "yes", "true", "1", "tumor", "tumour"}
NON_CANCER_VALUES = {"no", "false", "0", "normal", "non-cancer", "noncancer"}
LOCUS_SOURCE_CANDIDATES = ("classification", "source", "biotype", "db_origin")
LOCUS_CANCER_COLORS = {
    "Cancer": "#EF3F43",
    "Non-cancer": "#3B82C4",
    "Unannotated": "#9CA3AF",
}
LOCUS_AXIS_TICK_FONT_SIZE = 17
LOCUS_AXIS_TITLE_FONT_SIZE = 19


def locus_split_color_map(split_choice: str) -> dict[str, str] | None:
    """Keep cancer-status colors stable across every Locus Explorer summary."""
    return LOCUS_CANCER_COLORS if split_choice == "Cancer status" else None


def move_locus_x_axis_to_top(figure):
    """Show the quantitative x-axis title and tick labels above a locus plot."""
    figure.update_xaxes(
        side="top",
        showline=True,
        ticks="outside",
        tickfont=dict(size=LOCUS_AXIS_TICK_FONT_SIZE),
        title_font=dict(size=LOCUS_AXIS_TITLE_FONT_SIZE),
    )
    figure.update_yaxes(
        tickfont=dict(size=LOCUS_AXIS_TICK_FONT_SIZE),
        title_font=dict(size=LOCUS_AXIS_TITLE_FONT_SIZE),
    )
    return figure


def _clean_annotation(series: pd.Series, fallback: str = "Unannotated") -> pd.Series:
    cleaned = series.astype("string").str.strip()
    invalid = cleaned.str.lower().isin(INVALID_ANNOTATIONS) | cleaned.isna()
    return cleaned.mask(invalid, fallback)


def _cancer_status(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip().str.lower()
    labels = pd.Series("Unannotated", index=series.index, dtype="string")
    labels.loc[cleaned.isin(CANCER_VALUES)] = "Cancer"
    labels.loc[cleaned.isin(NON_CANCER_VALUES)] = "Non-cancer"
    return labels


def locus_source_columns(frame: pd.DataFrame) -> list[str]:
    """Return useful sample-source annotations, preferring biological class."""
    columns: list[str] = []
    for candidate in LOCUS_SOURCE_CANDIDATES:
        actual = find_column(frame, candidate)
        if actual is None or actual in columns:
            continue
        if _clean_annotation(frame[actual]).nunique(dropna=True) > 1:
            columns.append(actual)
    return columns


def _scope_database_mapping(frame: pd.DataFrame, database_name: str) -> pd.DataFrame:
    """Restrict shared metadata tables to the selected reference collection."""
    scoped = frame.copy()
    origin_col = find_column(scoped, "db_origin")
    if origin_col:
        origin = scoped[origin_col].astype("string").str.strip().str.lower()
        match = origin.eq(str(database_name).strip().lower())
        if match.any():
            scoped = scoped[match].copy()
    return scoped


def _apply_locus_grouping_selection(frame: pd.DataFrame, selection: dict | None) -> pd.DataFrame:
    scoped = frame.copy()
    if not selection:
        return scoped

    factor_col = find_column(scoped, str(selection.get("factor_column") or ""))
    selected_factor = selection.get("selected_factor")
    if factor_col and selected_factor and selected_factor != "ALL Factors":
        scoped = scoped[
            scoped[factor_col].astype("string").str.strip().eq(str(selected_factor))
        ].copy()

    filter_col = find_column(scoped, str(selection.get("filter_group_column") or ""))
    selected_values = [str(value) for value in selection.get("selected_filter_values", [])]
    if filter_col and selected_values:
        scoped = scoped[
            scoped[filter_col].astype("string").str.strip().isin(selected_values)
        ].copy()
    return scoped


def build_locus_binding_summary(
    hits: pd.DataFrame,
    database_mapping: pd.DataFrame,
    category_column: str,
    *,
    database_name: str = "",
    grouping_selection: dict | None = None,
    split_choice: str = "None",
    source_column: str | None = None,
) -> pd.DataFrame:
    """Calculate hit fractions using subgroup-specific database denominators."""
    baseline = _scope_database_mapping(database_mapping, database_name)
    baseline = _apply_locus_grouping_selection(baseline, grouping_selection)
    actual_category = find_column(baseline, category_column)
    if actual_category is None or baseline.empty:
        return pd.DataFrame()

    baseline[category_column] = _clean_annotation(baseline[actual_category])
    if split_choice == "Cancer status":
        cancer_col = find_column(baseline, "cancer")
        baseline["_split_group"] = (
            _cancer_status(baseline[cancer_col]) if cancer_col else "Unannotated"
        )
    elif split_choice == "Source / sample class" and source_column:
        actual_source = find_column(baseline, source_column)
        baseline["_split_group"] = (
            _clean_annotation(baseline[actual_source]) if actual_source else "Unannotated"
        )
    else:
        baseline["_split_group"] = "All tracks"

    hit_track_ids = hits["track_id"] if "track_id" in hits.columns else pd.Series(dtype=float)
    hit_ids = set(pd.to_numeric(hit_track_ids, errors="coerce").dropna().astype(int))
    baseline_track_ids = (
        baseline["track_id"] if "track_id" in baseline.columns else pd.Series(index=baseline.index, dtype=float)
    )
    baseline_ids = pd.to_numeric(baseline_track_ids, errors="coerce")
    hit_names = {
        str(value).strip()
        for value in hits.get("track_name", pd.Series(dtype="string")).dropna()
    }
    baseline_names = baseline.get(
        "track_name", pd.Series("", index=baseline.index, dtype="string")
    ).astype("string").str.strip()
    baseline["_is_hit"] = (
        baseline_ids.isin(hit_ids) | baseline_names.isin(hit_names)
    ).astype(int)
    summary = (
        baseline.groupby([category_column, "_split_group"], observed=True, dropna=False)
        .agg(
            Tracks_With_Binding=("_is_hit", "sum"),
            Total_Database_Tracks=("_is_hit", "size"),
        )
        .reset_index()
    )
    summary["Binding Consistency (%)"] = (
        summary["Tracks_With_Binding"] / summary["Total_Database_Tracks"] * 100.0
    )
    return summary


# =========================================================================
# --- TAB 7: SINGLE LOCUS SEARCH (ADVANCED BROWSER) ---
# =========================================================================
def render_tab7(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🔎 Locus Explorer")
            st.info(
                "Query a specific genomic coordinate or gene to discover which transcription factors or epigenetic marks bind there."
            )

        # --- STATE INITIALIZATION & HELPER FUNCTIONS ---
        if 'sl_executed' not in st.session_state:
            st.session_state['sl_executed'] = False
        if 'sl_res_master' not in st.session_state:
            st.session_state['sl_res_master'] = None
        if 'sl_loc_input' not in st.session_state:
            st.session_state['sl_loc_input'] = "chr12:102,955,000-102,963,000"
        if 'sl_query_coords' not in st.session_state:
            st.session_state['sl_query_coords'] = ("chr12", 102955000, 102963000)
        if 'sl_run_time' not in st.session_state:
            st.session_state['sl_run_time'] = 0.0

        def parse_loc(loc_str):
            clean = loc_str.replace(",", "").strip()
            m = re.match(r"(chr[\w\d_]+)[^\w\d_]+(\d+)[^\w\d_]+(\d+)", clean, re.IGNORECASE)
            if m:
                return m.groups()[0], int(m.groups()[1]), int(m.groups()[2])
            return None, None, None

        def shift_coord(action):
            c, s, e = parse_loc(st.session_state['sl_loc_input'])
            if c and s is not None and e is not None:
                w = e - s
                if action == 'left':
                    s, e = max(0, s - int(w * 0.5)), max(w, e - int(w * 0.5))
                elif action == 'right':
                    s, e = s + int(w * 0.5), e + int(w * 0.5)
                elif action == 'zoom_in':
                    s, e = s + int(w * 0.25), max(s + 100, e - int(w * 0.25))
                elif action == 'zoom_out':
                    s, e = max(0, s - int(w * 0.5)), e + int(w * 0.5)
                st.session_state['sl_loc_input'] = f"{c}:{int(s):,}-{int(e):,}"

        # --- 1. SMART INPUT AREA (Gene vs Coordinate) ---
        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True):
                locus_title_col, example_col, download_col = st.columns(
                    [2.5, 1, 1.15], vertical_alignment="center"
                )
                locus_title_col.markdown("#### Query locus")
                example_col.button(
                    "🧪 Run example",
                    key="sl_example_btn",
                    width="stretch",
                    on_click=activate_example,
                    args=("locus_ascl1",),
                    kwargs={
                        "description_key": "sl_example_id",
                        "state_values": {
                            "sl_mode": "🎯 By Coordinate",
                            "sl_loc_input": example_text("locus_ascl1"),
                            "sl_db_context": "All",
                            "sl_db_assay": "All",
                            "sl_db": "ENCODE Histone",
                            "t7_detail_factor::default": "H3K27ac",
                            "t7_detail_group::default::H3K27ac": "Organ",
                            "sl_executed": False,
                            "sl_res_master": None,
                        },
                        "clear_prefixes": ("t7_detail_",),
                        "pending_keys": ("sl_example_pending_run",),
                        "highlight_keys": (
                            "sl_mode",
                            "sl_loc_input",
                            "sl_db_context",
                            "sl_db_assay",
                            "sl_db",
                            "t7_detail_factor::default",
                            "t7_detail_group::default::H3K27ac",
                        ),
                    },
                )
                with download_col:
                    render_example_download("locus_ascl1")
                search_mode = st.radio("Search Method", ["🎯 By Coordinate", "🧬 By Gene Symbol"], horizontal=True, key="sl_mode", help="Search a genomic interval directly or retrieve a gene region from its symbol.")

                if search_mode == "🧬 By Gene Symbol":
                    st.caption("🔬 **Use Case:** Best for investigating promoter and cis-regulatory landscapes of a known target gene.")
                    g_col1, g_col2, g_col3 = st.columns([2, 1, 1])
                    gene_query = g_col1.text_input("Gene Symbol (e.g., MYC, ASCL1)", key="sl_gene_q", help="Enter an HGNC gene symbol to retrieve its annotated genomic coordinates.").strip().upper()
                    flank_bp = g_col2.number_input("Flank (bp)", value=5000, step=1000, key="sl_flank", help="Extend the retrieved gene interval by this many bases on both sides.")

                    with g_col3:
                        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
                        if st.button("Fetch Coordinates", width="stretch", key="sl_fetch_gene"):
                            if gene_query:
                                gene_idx = get_gtf_gene_index()
                                if gene_query in gene_idx:
                                    gdata = gene_idx[gene_query]
                                    c, s, e = gdata['chrom'], gdata['start'], gdata['end']
                                    st.session_state['sl_loc_input'] = f"{c}:{max(0, s - flank_bp):,}-{e + flank_bp:,}"
                                    st.rerun()
                                else:
                                    st.error(f"Gene '{gene_query}' not found in annotation index.")
                else:
                    st.caption("🔬 **Use Case:** Best for exploring specific non-coding regions, GWAS SNPs, or custom intervals.")

                locus_input = st.text_input("Target Window", key="sl_loc_input", help="Genomic interval to inspect, written as chromosome:start-end.")

                # Interactive Navigation Buttons
                nav1, nav2, nav3, nav4 = st.columns(4)
                nav1.button("⬅️ Pan Left (50%)", on_click=shift_coord, args=('left',), width="stretch")
                nav2.button("➡️ Pan Right (50%)", on_click=shift_coord, args=('right',), width="stretch")
                nav3.button("🔍 Zoom In (25%)", on_click=shift_coord, args=('zoom_in',), width="stretch")
                nav4.button("🔭 Zoom Out (50%)", on_click=shift_coord, args=('zoom_out',), width="stretch")
                run_search = st.button(
                    "🚀 Search Locus",
                    type="primary",
                    width="stretch",
                )
            render_example_banner("sl_example_id")

        with col2:
            with st.container(border=True):
                st.markdown("#### Reference collection")
                sel_db_sl = render_database_selector(
                    "Reference database",
                    key="sl_db",
                    database_config=db_config,
                    help="Choose the epigenetic database to scan. Single Locus Search profiles binding reproducibility across independent tracks."
                )
                min_db_peaks_sl, min_ref_samples_sl = render_reference_filters(
                    key_prefix="sl_reference",
                    database_name=sel_db_sl,
                )

                is_single_point = is_single_observation_reference(sel_db_sl)

                if is_single_point:
                    st.info(
                        "ℹ️ **Single-track reference:** CATlas and Fetal Lung contain one track per cell type. "
                        "Results are therefore displayed as bar charts; replicate-distribution statistics do not apply."
                    )
                else:
                    st.write("")

        # --- 2. EXECUTION PIPELINE ---
        if run_search or st.session_state.pop("sl_example_pending_run", False):
            if not locus_input:
                st.warning("Please enter a genomic coordinate.")
            else:
                chrom, start, end = parse_loc(locus_input)

                if not chrom:
                    st.error("🚨 Invalid format! Please use notation like 'chr1:1,000,000-1,050,000'")
                elif start >= end:
                    st.error("🚨 Start coordinate must be strictly less than the end coordinate.")
                elif (end - start) > 5_000_000:
                    st.error(f"🚨 Window too large ({(end - start) / 1e6:.1f} Mb). Maximum permitted window is 5 Mb.")
                else:
                    usage_run = UsageRun("single_locus")
                    try:
                        t0_sl = time.time()
                        pbar = st.progress(0, text=f"Querying {chrom}:{start:,}-{end:,}...")

                        single_bed_bytes = f"{chrom}\t{start}\t{end}\n".encode('utf-8')
                        db_p = db_config[sel_db_sl]["path"]

                        res = run_peaksig(db_p, single_bed_bytes, pbar=pbar)
                        res = res[res['track_bins_total'] >= min_db_peaks_sl].copy()

                        pbar.progress(80, text="Filtering active binding footprints...")
                        hits = res[res['exact_overlap_query_peaks'] > 0].copy()

                        if hits.empty:
                            pbar.empty()
                            st.warning(f"No binding overlaps found in {sel_db_sl} for this region.")
                            st.session_state['sl_executed'] = False
                            st.session_state['sl_res_master'] = None
                        else:
                            map_df = load_database_mapping(db_config[sel_db_sl]["map"]).reset_index()
                            df_merged = merge_track_metadata(hits, map_df)

                            for c in df_merged.columns:
                                if df_merged[c].dtype == object:
                                    df_merged[c] = df_merged[c].fillna('Unknown')

                            label_col_sl = next(
                                (
                                    find_column(df_merged, candidate)
                                    for candidate in ("Factor", "cell_type", "cell_line", "ontology", "tissue", "track_name")
                                    if find_column(df_merged, candidate) is not None
                                ),
                                None,
                            )
                            if label_col_sl is not None and min_ref_samples_sl > 1:
                                label_counts_sl = df_merged.groupby(
                                    label_col_sl,
                                    observed=True,
                                )[label_col_sl].transform('size')
                                df_merged = df_merged[label_counts_sl >= min_ref_samples_sl].copy()

                            if df_merged.empty:
                                pbar.empty()
                                st.warning(
                                    "No binding tracks passed the reference peak-count and label-size filters."
                                )
                                st.session_state['sl_executed'] = False
                                st.session_state['sl_res_master'] = None
                                usage_run.finish(succeeded=True)
                                return

                            df_merged['Exact Track Hits'] = df_merged['exact_overlap_query_peaks'].fillna(0).astype(int)
                            df_merged['Total Track Peaks'] = df_merged.get('track_peaks_total', 0).fillna(0).astype(int)
                            df_merged['Track Jaccard'] = df_merged.get('global_jaccard', 0.0).fillna(0.0).astype(float)

                            st.session_state['sl_res_master'] = df_merged
                            st.session_state['sl_executed'] = True
                            st.session_state['sl_active_db'] = sel_db_sl
                            st.session_state['sl_query_coords'] = (chrom, start, end)
                            st.session_state['sl_run_time'] = time.time() - t0_sl
                            st.session_state['download_archive']["tab7"]["table"] = df_merged.copy()

                            pbar.progress(100, text="Complete!")
                            time.sleep(0.3)
                            pbar.empty()
                        usage_run.finish(succeeded=True)

                    except subprocess.CalledProcessError as e:
                        usage_run.fail(e)
                        st.error(f"🚨 Rust Backend Crashed!\n**Error:** {e.stderr}")
                    except Exception as e:
                        usage_run.fail(e)
                        st.error(f"🚨 Pipeline Error: {e}")

        # =========================================================================
        # --- RESULTS DISPLAY BLOCK ---
        # =========================================================================
        if st.session_state.get('sl_executed') and st.session_state.get('sl_res_master') is not None:
            try:
                df_res = st.session_state['sl_res_master'].copy()
                q_chrom, q_start, q_end = st.session_state.get('sl_query_coords', ("Unknown", 0, 0))
                active_sl_db = st.session_state.get('sl_active_db', sel_db_sl)
                single_reference_results = is_single_observation_reference(active_sl_db)

                st.info(f"Execution Time: {st.session_state.get('sl_run_time', 0.0):.2f} seconds")

                df_res, detailed_label, grouping_selection = render_factor_grouping_controls(
                    df_res,
                    key_prefix="t7_detail",
                    database_name=active_sl_db,
                    return_selection=True,
                )
                if df_res.empty:
                    st.warning("No tracks remain after the factor/annotation filters.")

                col_map = {c.lower(): c for c in df_res.columns}
                plot_label = detailed_label
                for candidate in ['factor', 'cell_type', 'cell_line', 'ontology', 'tissue']:
                    if plot_label == 'track_name' and candidate in col_map and not (df_res[col_map[candidate]].astype(str).isin(["None", "Unknown", "nan", "NaN", ""])).all():
                        plot_label = col_map[candidate]
                        break

                map_df_baseline = load_database_mapping(
                    db_config[active_sl_db]["map"]
                ).reset_index()
                scoped_baseline = _apply_locus_grouping_selection(
                    _scope_database_mapping(map_df_baseline, active_sl_db),
                    grouping_selection,
                )
                source_columns = locus_source_columns(scoped_baseline)
                split_options = ["None"]
                cancer_col = find_column(scoped_baseline, "cancer")
                if cancer_col and _cancer_status(scoped_baseline[cancer_col]).nunique() > 1:
                    split_options.append("Cancer status")
                if source_columns:
                    split_options.append("Source / sample class")

                # 1. Filter and display adjustments
                st.markdown("### 🎯 Filter Adjustments")
                filter_col, top_col, split_col = st.columns(3)
                min_samp_sl = filter_col.number_input(
                    f"Min total tracks per {plot_label}", min_value=1, max_value=500,
                    value=1 if single_reference_results else 5, step=1,
                    key=f"sl_min_samp_filt_{active_sl_db}",
                    help="Hide categories represented by fewer than this number of reference tracks.",
                )
                top_n = top_col.slider(
                    "Number of top categories", min_value=10, max_value=50,
                    value=20, step=5, key="sl_top_n",
                    help="Maximum number of categories to display, ranked by binding percentage.",
                )
                split_choice = split_col.selectbox(
                    "Split summary bars by", split_options, key=f"sl_bar_split_{active_sl_db}",
                    help=(
                        "Consistency is recalculated within each subgroup using the matching "
                        "subgroup's total database-track count as its denominator."
                    ),
                )
                source_column = None
                if split_choice == "Source / sample class":
                    source_column = st.selectbox(
                        "Source annotation",
                        source_columns,
                        key=f"sl_bar_source_{active_sl_db}",
                        format_func=lambda value: {
                            "classification": "Classification",
                            "source": "Source collection",
                            "biotype": "Biotype",
                            "db_origin": "Database source",
                        }.get(str(value).lower(), str(value)),
                        help="Annotation column used to divide the binding-percentage bars into source groups.",
                    )

                # 2. Metrics Calculations
                overall_summary = build_locus_binding_summary(
                    df_res, map_df_baseline, plot_label,
                    database_name=active_sl_db,
                    grouping_selection=grouping_selection,
                )
                split_summary = build_locus_binding_summary(
                    df_res, map_df_baseline, plot_label,
                    database_name=active_sl_db,
                    grouping_selection=grouping_selection,
                    split_choice=split_choice,
                    source_column=source_column,
                )
                overall_summary = overall_summary[
                    (overall_summary['Tracks_With_Binding'] > 0)
                    & (overall_summary['Total_Database_Tracks'] >= min_samp_sl)
                ].copy()
                valid_surviving_factors = overall_summary[plot_label].unique()
                ranked_consistency = (
                    overall_summary.sort_values('Binding Consistency (%)', ascending=False)
                    .head(top_n)[plot_label].tolist()
                )
                top_freq_plot = split_summary[
                    split_summary[plot_label].isin(ranked_consistency)
                ].copy()
                split_active = split_choice != "None"

                # 3. Profiles
                st.divider()

                # Profile 1: Binding Consistency
                if not top_freq_plot.empty:
                    st.subheader(f"📊 Biological Binding Consistency by {plot_label} (Top {top_n})")
                    if single_reference_results:
                        st.markdown("**What this shows:** Whether each single cell-type track overlaps the queried locus.")
                    else:
                        st.markdown("**What this shows:** Percentage of binding across datasets.")

                    common_freq_args = dict(
                        data_frame=top_freq_plot,
                        x='Binding Consistency (%)',
                        y=plot_label,
                        orientation='h',
                        template='simple_white',
                        height=categorical_plot_height(
                            len(ranked_consistency), split=split_active, has_legend=split_active
                        ),
                        category_orders={plot_label: list(reversed(ranked_consistency))},
                        hover_data={
                            'Tracks_With_Binding': True,
                            'Total_Database_Tracks': True,
                            'Binding Consistency (%)': ':.2f',
                        },
                    )
                    if split_active:
                        fig_freq = px.bar(
                            **common_freq_args, color='_split_group', barmode='group',
                            labels={'_split_group': 'Subgroup'},
                            color_discrete_map=locus_split_color_map(split_choice),
                        )
                    else:
                        fig_freq = px.bar(
                            **common_freq_args, color='Binding Consistency (%)',
                            color_continuous_scale='Teal',
                        )
                    fig_freq.update_layout(
                        yaxis={'categoryorder': 'array', 'categoryarray': list(reversed(ranked_consistency))},
                        showlegend=split_active,
                        legend_title_text="Subgroup",
                        margin=dict(l=150, r=30, t=70, b=40),
                    )
                    fig_freq = move_locus_x_axis_to_top(fig_freq)
                    st.session_state['download_archive']["tab7"]["plot_consistency"] = fig_freq
                    render_responsive_plotly_chart(fig_freq, key="t7_plot_consistency")
                    render_plotly_figure_downloads(
                        fig_freq,
                        file_stem="PeakSig_Locus_Binding_Consistency",
                        key_prefix="t7_consistency_download",
                    )

                st.divider()

                # Profile 2: Absolute Track Counts
                ranked_counts = (
                    overall_summary.sort_values('Total_Database_Tracks', ascending=False)
                    .head(top_n)[plot_label].tolist()
                )
                top_counts = split_summary[split_summary[plot_label].isin(ranked_counts)].copy()
                if not top_counts.empty:
                    st.subheader(f"📊 Absolute Track Counts by {plot_label} (Top {top_n})")
                    st.markdown("**What this shows:** Total volume of raw experimental evidence available in the database.")

                    common_count_args = dict(
                        data_frame=top_counts,
                        x='Total_Database_Tracks',
                        y=plot_label,
                        orientation='h',
                        template='simple_white',
                        height=categorical_plot_height(
                            len(ranked_counts), split=split_active, has_legend=split_active
                        ),
                        category_orders={plot_label: list(reversed(ranked_counts))},
                        hover_data={
                            'Tracks_With_Binding': True,
                            'Total_Database_Tracks': True,
                        },
                    )
                    if split_active:
                        fig_counts = px.bar(
                            **common_count_args, color='_split_group', barmode='group',
                            labels={'_split_group': 'Subgroup'},
                            color_discrete_map=locus_split_color_map(split_choice),
                        )
                    else:
                        fig_counts = px.bar(
                            **common_count_args, color='Total_Database_Tracks',
                            color_continuous_scale='Teal',
                        )
                    fig_counts.update_layout(
                        yaxis={'categoryorder': 'array', 'categoryarray': list(reversed(ranked_counts))},
                        showlegend=split_active,
                        legend_title_text="Subgroup",
                        margin=dict(l=150, r=30, t=70, b=40),
                    )
                    fig_counts = move_locus_x_axis_to_top(fig_counts)
                    st.session_state['download_archive']["tab7"]["plot_counts"] = fig_counts
                    render_responsive_plotly_chart(fig_counts, key="t7_plot_counts")
                    render_plotly_figure_downloads(
                        fig_counts,
                        file_stem="PeakSig_Locus_Absolute_Track_Counts",
                        key_prefix="t7_counts_download",
                    )

                st.divider()

                # Profile 3: Jaccard Distribution
                df_jaccard = df_res[(df_res[plot_label].isin(valid_surviving_factors)) & (df_res['Track Jaccard'] > 0)].copy()

                if not df_jaccard.empty:
                    if not single_reference_results:
                        jaccard_counts = df_jaccard[plot_label].value_counts()
                        valid_box_factors = jaccard_counts[jaccard_counts >= 2].index
                        df_jaccard = df_jaccard[df_jaccard[plot_label].isin(valid_box_factors)]

                if not df_jaccard.empty:
                    st.subheader(f"📊 Structural Alignment (Jaccard Index) by {plot_label}")
                    st.markdown("**What this shows:** Structural precision of the overlap (closer to 1.0 = tighter boundary alignment).")

                    ord_jaccard = df_jaccard.groupby(plot_label)['Track Jaccard'].median().sort_values().tail(top_n).index[::-1]
                    df_jaccard = df_jaccard[df_jaccard[plot_label].isin(ord_jaccard)]

                    if single_reference_results:
                        fig_jacc = px.bar(
                            df_jaccard, x='Track Jaccard', y=plot_label, color=plot_label,
                            category_orders={plot_label: list(ord_jaccard)}, template='simple_white',
                            height=categorical_plot_height(len(ord_jaccard)), orientation='h',
                            hover_data=[column for column in ('track_name', 'Exact Track Hits')
                                        if column in df_jaccard.columns],
                        )
                        fig_jacc.update_traces(
                            marker=dict(line=dict(color='rgba(0,0,0,0.8)', width=1.3)),
                            opacity=0.85,
                        )
                    else:
                        fig_jacc = px.box(
                            df_jaccard, x='Track Jaccard', y=plot_label, color=plot_label,
                            category_orders={plot_label: list(ord_jaccard)}, template='simple_white',
                            height=categorical_plot_height(len(ord_jaccard)), points=False
                        )

                    fig_jacc.update_layout(
                        showlegend=False, boxgap=0.3,
                        yaxis={'autorange': True, 'showgrid': False},
                        font=dict(size=14), margin=dict(l=150, t=70)
                    )
                    fig_jacc = move_locus_x_axis_to_top(fig_jacc)

                    if len(ord_jaccard) < 60:
                        for i in range(len(ord_jaccard) - 1):
                            fig_jacc.add_hline(y=i + 0.5, line_width=1, line_color="rgba(128, 128, 128, 0.08)", layer="below")
                        for i in range(0, len(ord_jaccard), 2):
                            fig_jacc.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.03)", layer="below", line_width=0)
                    else:
                        fig_jacc.update_yaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.08)", gridwidth=1)

                    st.session_state['download_archive']["tab7"]["plot_jaccard"] = fig_jacc

                    render_responsive_plotly_chart(fig_jacc, key="t7_plot_jaccard")
                    render_plotly_figure_downloads(
                        fig_jacc,
                        file_stem="PeakSig_Locus_Jaccard_Distribution",
                        key_prefix="t7_jaccard_download",
                    )

                # 4. Raw overlap table (kept last so the visual summaries appear first)
                st.divider()
                st.subheader("📋 Raw Overlap Results")
                st.markdown(f"**Viewing:** `{q_chrom}:{q_start:,}-{q_end:,}`")
                st.caption(
                    "All database tracks physically intersecting your target window, "
                    "sorted by structural alignment (Jaccard Index). The table includes "
                    "the complete overlap output and all available reference metadata and annotations."
                )

                locus_output_table = df_res.copy()
                locus_output_table["Query_Locus"] = f"{q_chrom}:{q_start}-{q_end}"
                locus_output_table["Reference_Database"] = active_sl_db
                locus_output_table = locus_output_table.sort_values(
                    "Track Jaccard",
                    ascending=False,
                    kind="stable",
                )

                priority_cols = [
                    "Query_Locus", "Reference_Database", "track_id", "track_name",
                    "display_name", "Factor", plot_label, "Exact Track Hits",
                    "Total Track Peaks", "Track Jaccard", "giggle_score",
                    "exact_overlap_query_peaks", "track_peaks_total", "global_jaccard",
                ]
                ordered_cols = []
                for column in priority_cols:
                    if column in locus_output_table.columns and column not in ordered_cols:
                        ordered_cols.append(column)
                ordered_cols.extend(
                    column
                    for column in locus_output_table.columns
                    if column not in ordered_cols
                )
                locus_output_table = locus_output_table.loc[:, ordered_cols]

                _, locus_download_col = st.columns([3, 1])
                locus_download_col.download_button(
                    "Download annotated overlap table (.CSV)",
                    data=locus_output_table.to_csv(index=False).encode("utf-8"),
                    file_name="PeakSig_locus_annotated_overlaps.csv",
                    mime="text/csv",
                    key="t7_download_annotated_overlap_table",
                    width="stretch",
                    help="Download every overlap statistic together with the available track metadata and annotations.",
                )

                locus_formatters = {
                    column: formatter
                    for column, formatter in {
                        "Track Jaccard": "{:.5f}",
                        "global_jaccard": "{:.5f}",
                        "local_jaccard": "{:.5f}",
                        "Exact Track Hits": "{:,}",
                        "Total Track Peaks": "{:,}",
                        "exact_overlap_query_peaks": "{:,}",
                        "track_peaks_total": "{:,}",
                        "giggle_score": "{:,.1f}",
                        "odds_ratio": "{:.4f}",
                        "fisher_pvalue": "{:.2e}",
                    }.items()
                    if column in locus_output_table.columns
                }
                st.dataframe(
                    locus_output_table.style.format(locus_formatters, na_rep="-"),
                    width="stretch",
                    hide_index=True,
                )

            except Exception as e:
                import traceback
                st.error("🚨 CRITICAL UI CRASH IN RESULTS DISPLAY 🚨")
                st.code(traceback.format_exc())
