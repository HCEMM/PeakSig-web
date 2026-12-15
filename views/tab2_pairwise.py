# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy.stats import chi2

from config import db_config
from utils import (
    run_peaksig,
    run_differential_analysis,
    add_fdr_qvalues,
    load_database_mapping,
    merge_track_metadata,
)
from peaksig.ui_grouping import add_bordered_boxplot_points, render_factor_grouping_controls
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_shell import persistent_file_uploader


# ====================================
# --- TAB 2: TWO-SAMPLE COMPARISON ---
# ====================================
def render_tab2(tab_container):
    with tab_container:
        st.header("⚖️ Comparative Enrichment Analysis")
        st.info(
            "This analysis compares the enrichment of two distinct experimental conditions, "
            "highlighting the epigenetic tracks that are globally biased or uniquely enriched in one sample relative to the other."
        )

        col1, col2 = st.columns(2)
        with col1:
            file_a = persistent_file_uploader("Upload File A", type=["bed", "broadPeak", "narrowPeak"], key="t_a")
        with col2:
            file_b = persistent_file_uploader("Upload File B", type=["bed", "broadPeak", "narrowPeak"], key="t_b")

        sel_db_t = st.selectbox("Select Database", options=list(db_config.keys()), key="t_db")
        min_peaks_t = st.number_input("Filter: Min peaks in Database Track", value=1000, key="t_peak_filt")

        min_samp_t = 1
        db_check_t_ui = sel_db_t.upper() if sel_db_t else ""
        if "CISTROME" in db_check_t_ui or "ENCODE" in db_check_t_ui or "TCGA" in db_check_t_ui:
            min_samp_t = st.number_input("Min samples per Factor/Label", 1, 100, 5, key="t_min")

        ot = st.slider("Overlap Threshold", 0.0, 1.0, 0.25, key="t_ot")

        # Dynamic Pre-Run Organ Filter (ENCODE)
        selected_organs_t = None
        if "ENCODE" in db_check_t_ui:
            try:
                map_df_pre = load_database_mapping(db_config[sel_db_t]["map"])
                if 'broad_organ' in map_df_pre.columns:
                    map_df_pre['broad_organ'] = map_df_pre['broad_organ'].replace(
                        to_replace=r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True
                    )
                    available_organs = sorted(map_df_pre['broad_organ'].dropna().unique())

                    if len(available_organs) > 0:
                        st.markdown("#### Tissue/Organ System Filter")
                        organ_options_t = ["ALL"] + available_organs
                        ui_selection = st.multiselect(
                            "Select systems to include:",
                            options=organ_options_t,
                            default=["ALL"],
                            key="t2_organ_sel"
                        )
                        selected_organs_t = available_organs if "ALL" in ui_selection else ui_selection
            except Exception:
                pass

        if 'tab2_g_executed' not in st.session_state:
            st.session_state['tab2_g_executed'] = False
        if 'tab2_u_executed' not in st.session_state:
            st.session_state['tab2_u_executed'] = False

        # -------------------------------------------------------------------------
        # PART 1: GLOBAL BIAS (Independent intersections)
        # -------------------------------------------------------------------------
        st.subheader("🌐 Part 1: Global Relative Enrichment")
        st.info("This analysis independently intersects both samples against the full reference database.")
        st.divider()

        start_time_g = time.time()
        if file_a and file_b:
            bytes_a = file_a.getvalue()
            bytes_b = file_b.getvalue()

            if st.button("🚀 Run Global", key="t_btn_g"):
                try:
                    pbar = st.progress(0, text="Initializing Global Analysis...")
                    db_p = db_config[sel_db_t]["path"]

                    pbar.progress(15, text="Scoring Sample A against database...")
                    ra = run_peaksig(db_p, bytes_a, pbar=pbar)

                    pbar.progress(50, text="Scoring Sample B against database...")
                    rb = run_peaksig(db_p, bytes_b, pbar=pbar)

                    pbar.progress(80, text="Calculating Contingency Tables & Chi-Square...")

                    q_total_a = len(bytes_a.strip().split(b'\n'))
                    q_total_b = len(bytes_b.strip().split(b'\n'))

                    ra.set_index('track_id', inplace=True)
                    rb.set_index('track_id', inplace=True)

                    m_df = load_database_mapping(db_config[sel_db_t]["map"])
                    if m_df.index.name == 'track_id':
                        m_df = m_df.reset_index()

                    df = ra[['track_name', 'exact_overlap_query_peaks', 'giggle_score']].join(
                        rb[['exact_overlap_query_peaks']], lsuffix='_a', rsuffix='_b', how='inner'
                    ).reset_index()
                    df = merge_track_metadata(df, m_df)

                    df['a_shared'] = df['exact_overlap_query_peaks_a'].fillna(0).astype(int)
                    df['a_unshared'] = np.maximum(0, q_total_a - df['a_shared'])
                    df['b_shared'] = df['exact_overlap_query_peaks_b'].fillna(0).astype(int)
                    df['b_unshared'] = np.maximum(0, q_total_b - df['b_shared'])

                    df = df[(df['a_shared'] > 10) | (df['b_shared'] > 10)]

                    if not df.empty:
                        a_sh = df['a_shared'].fillna(0).to_numpy().astype(float)
                        a_un = df['a_unshared'].fillna(0).to_numpy().astype(float)
                        b_sh = df['b_shared'].fillna(0).to_numpy().astype(float)
                        b_un = df['b_unshared'].fillna(0).to_numpy().astype(float)

                        df['OR'] = (a_sh * b_un) / ((a_un * b_sh) + 1e-5)
                        df['Log2OR'] = np.log2(df['OR'].replace(0, 0.001))

                        total = a_sh + a_un + b_sh + b_un
                        exp_a_sh = ((a_sh + a_un) * (a_sh + b_sh)) / total
                        exp_a_un = ((a_sh + a_un) * (a_un + b_un)) / total
                        exp_b_sh = ((b_sh + b_un) * (a_sh + b_sh)) / total
                        exp_b_un = ((b_sh + b_un) * (a_un + b_un)) / total

                        chi2_stat = (np.abs(a_sh - exp_a_sh) - 0.5) ** 2 / exp_a_sh + \
                                    (np.abs(a_un - exp_a_un) - 0.5) ** 2 / exp_a_un + \
                                    (np.abs(b_sh - exp_b_sh) - 0.5) ** 2 / exp_b_sh + \
                                    (np.abs(b_un - exp_b_un) - 0.5) ** 2 / exp_b_un

                        df['Pval'] = chi2.sf(chi2_stat, df=1)
                        df = add_fdr_qvalues(df, pval_col='Pval')

                        st.session_state['t_res_g'] = df.copy()
                        st.session_state['tab2_g_executed'] = True
                        st.session_state['download_archive']["tab2_p1"]["table"] = df.copy()

                        pbar.progress(100, text="Complete!")
                        pbar.empty()

                except Exception as e:
                    st.error(f"Error: {e}")

            # --- PART 1 DISPLAY ---
            if st.session_state.get('tab2_g_executed') and 't_res_g' in st.session_state:
                try:
                    end_time = time.time()
                    run_time = end_time - start_time_g
                    st.info(f"Execution Time: {run_time:.2f} seconds")

                    df_g = st.session_state['t_res_g'].copy()

                    df_g, detailed_label_g = render_factor_grouping_controls(
                        df_g, key_prefix="t2_global_detail", database_name=sel_db_t
                    )
                    if df_g.empty:
                        st.warning("No tracks remain after the factor/annotation filters.")

                    if selected_organs_t is not None and 'broad_organ' in df_g.columns and len(selected_organs_t) > 0:
                        df_g['broad_organ'] = df_g['broad_organ'].replace(
                            to_replace=r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True)
                        if not (len(selected_organs_t) == 1 and selected_organs_t[0] == "ALL"):
                            df_g = df_g[df_g['broad_organ'].isin(selected_organs_t)]

                        if df_g.empty:
                            st.error("🚨 All tracks have been filtered out! Please select at least one organ system.")
                            st.stop()

                    col_map_g = {c.lower(): c for c in df_g.columns}
                    plot_label_g = detailed_label_g

                    if plot_label_g == 'track_name' and 'factor' in col_map_g and not (
                            df_g[col_map_g['factor']].astype(str).isin(["None", "Unknown", "nan", "NaN", ""])).all():
                        plot_label_g = col_map_g['factor']
                    elif 'cell_type' in col_map_g:
                        plot_label_g = col_map_g['cell_type']
                    elif 'cell_line' in col_map_g:
                        plot_label_g = col_map_g['cell_line']
                    elif 'ontology' in col_map_g:
                        plot_label_g = col_map_g['ontology']
                    elif 'tissue' in col_map_g:
                        plot_label_g = col_map_g['tissue']

                    df_g[plot_label_g] = df_g[plot_label_g].replace(to_replace=r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$',
                                                                    value=np.nan, regex=True)
                    if plot_label_g != 'track_name':
                        df_g[plot_label_g] = df_g[plot_label_g].fillna("Unannotated / Other")

                    stats_g = df_g.groupby(plot_label_g)['track_id'].count()
                    df_t_g = df_g[df_g[plot_label_g].isin(stats_g[stats_g >= min_samp_t].index)]

                    if not df_t_g.empty:
                        base_cols_g = [plot_label_g, 'broad_organ', 'a_shared', 'b_shared', 'OR', 'Log2OR', 'Pval', 'FDR_qval']
                        cols_to_show_g = [c for c in base_cols_g if c in df_t_g.columns]
                        st.dataframe(df_t_g[cols_to_show_g].sort_values('Pval').style.format(
                            {'Pval': '{:.2e}', 'FDR_qval': '{:.2e}', 'Log2OR': '{:.4f}', 'OR': '{:.4f}'}), width="stretch")

                        st.divider()

                        # 1. Rank all unique factors by median Log2OR
                        sorted_medians_g = df_t_g.groupby(plot_label_g)['Log2OR'].median().sort_values(ascending=False)
                        total_factors_g = len(sorted_medians_g)

                        # 2. User selection control with hover tooltip
                        col_top_ctrl, _ = st.columns([1.5, 2.5])
                        top_n_total = col_top_ctrl.number_input(
                            "Top Factors to Display (Positive & Negative)",
                            min_value=4,
                            max_value=max(4, total_factors_g),
                            value=min(50, total_factors_g),
                            step=2,
                            key="t2_p1_top_n_factors",
                            help="Hover to adjust the total number of bidirectional factors displayed. Half will be the strongest positive Log2(OR) (Sample A-enriched) and half will be the strongest negative Log2(OR) (Sample B-enriched)."
                        )

                        # 3. Extract top N/2 positive and top N/2 negative tails
                        half_n = int(top_n_total // 2)
                        if total_factors_g > top_n_total:
                            top_positive = sorted_medians_g.head(half_n)
                            top_negative = sorted_medians_g.tail(half_n)
                            # Combine without duplicates while maintaining descending order
                            selected_labels = list(dict.fromkeys(list(top_positive.index) + list(top_negative.index)))
                            ord_g = pd.Index(selected_labels)
                        else:
                            ord_g = sorted_medians_g.index

                        df_plot_g = df_t_g[df_t_g[plot_label_g].isin(ord_g)].copy()

                        if not df_plot_g.empty:
                            st.subheader(
                                f"🌐 Part 1: Top {len(ord_g)} Global Enrichment Profile ({plot_label_g.capitalize()})")

                            h_data_g = ['giggle_score', 'a_shared', 'b_shared', 'Pval', 'FDR_qval']
                            for c in ['Ontology', 'Tissue', 'Factor', 'Cell_Type', 'Cell_line', 'broad_organ']:
                                if c in df_plot_g.columns and c != plot_label_g:
                                    h_data_g.append(c)

                            max_tracks_g = df_plot_g.groupby(plot_label_g)['track_id'].count().max()
                            is_agg_g = max_tracks_g > 1

                            chart_height_g = max(700, len(ord_g) * 52)

                            if is_agg_g:
                                fig_g = px.box(df_plot_g, x='Log2OR', y=plot_label_g, color=plot_label_g,
                                               category_orders={plot_label_g: list(ord_g)}, hover_data=h_data_g,
                                               template='simple_white', height=chart_height_g, points=False,
                                               color_discrete_sequence=px.colors.qualitative.Plotly)
                                fig_g = add_bordered_boxplot_points(
                                    fig_g, df_plot_g, x='Log2OR', y=plot_label_g,
                                    category_order=list(ord_g),
                                )
                            else:
                                fig_g = px.bar(df_plot_g, x='Log2OR', y=plot_label_g, color=plot_label_g,
                                               category_orders={plot_label_g: list(ord_g)}, hover_data=h_data_g,
                                               color_discrete_sequence=px.colors.qualitative.Plotly,
                                               orientation='h', template='simple_white', height=chart_height_g)

                                for trace in fig_g.data:
                                    trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                    trace.marker.line.width = 1

                            fig_g.add_vline(x=0, line_dash="dash", line_color="red", line_width=2)

                            fig_g.update_layout(
                                showlegend=bool(is_agg_g), boxgap=0.12, boxgroupgap=0.04, bargap=0.45, violingap=0.45,
                                yaxis={'autorange': True, 'showgrid': False, 'showline': False},
                                xaxis={
                                    'side': 'top', 'showgrid': True, 'gridwidth': 1,
                                    'gridcolor': "rgba(200, 200, 200, 0.4)", 'showline': False, 'zeroline': False
                                },
                                font=dict(size=18), margin=dict(l=150, t=80, b=20, r=20)
                            )

                            fig_g.update_xaxes(tickfont=dict(size=17), title_font=dict(size=19))
                            fig_g.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))

                            if len(ord_g) < 60:
                                for i in range(len(ord_g) - 1):
                                    fig_g.add_hline(y=i + 0.5, line_width=1, line_color="rgba(128, 128, 128, 0.08)",
                                                    layer="below")
                                for i in range(0, len(ord_g), 2):
                                    fig_g.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.03)",
                                                    layer="below", line_width=0)
                            else:
                                for i in range(0, len(ord_g), 2):
                                    fig_g.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.03)",
                                                    layer="below", line_width=0)
                                fig_g.update_yaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.08)", gridwidth=1)

                            st.session_state['download_archive']["tab2_p1"]["table"] = df_plot_g.copy()
                            st.session_state['download_archive']["tab2_p1"]["plot"] = fig_g

                            with st.container(height=700):
                                st.plotly_chart(
                                    apply_black_plot_text(fig_g),
                                    width="stretch",
                                    key="t2_part1_plot_fast",
                                )

                except Exception as e:
                    import traceback
                    st.error(f"UI Error Part 1 Rendering: {e}")
                    st.code(traceback.format_exc())

        # -------------------------------------------------------------------------
        # PART 2: UNIQUE PEAKS (Differential Feature Discovery)
        # -------------------------------------------------------------------------
        st.divider()
        st.subheader("📊 Part 2: Differential Feature Discovery")
        st.info("This analysis identifies the regulatory signatures that truly differentiate the two samples.")
        st.divider()

        start_time_u = time.time()
        if file_a and file_b:
            if st.button("🚀 Run Unique", key="t_btn_u"):
                try:
                    pbar = st.progress(0, text="Initializing Differential Discovery...")
                    db_p_path = db_config[sel_db_t]["path"]
                    map_path = db_config[sel_db_t]["map"]

                    rua, rub = run_differential_analysis(db_p_path, bytes_a, bytes_b, ot, pbar=pbar)
                    pbar.progress(95, text="Calculating background comparisons...")

                    def process_unique(rdf, label):
                        rdf = rdf[rdf['track_bins_total'] >= min_peaks_t].copy()
                        if rdf.empty:
                            return pd.DataFrame(columns=['track_id', 'giggle_score', 'OR', 'Pval', 'Type'])

                        obs = rdf['exact_overlap_query_peaks'].fillna(0).to_numpy().astype(float)
                        total_minus_obs = np.maximum(1.0, rdf['track_bins_total'].to_numpy().astype(float) - obs)
                        ctrl_1, ctrl_2 = np.full_like(obs, 10.0), np.full_like(obs, 1000.0)

                        rdf['OR'] = (obs * ctrl_2) / ((ctrl_1 * total_minus_obs) + 1e-5)
                        n_total = obs + ctrl_1 + total_minus_obs + ctrl_2
                        exp_1 = ((obs + ctrl_1) * (obs + total_minus_obs)) / n_total
                        exp_2 = ((obs + ctrl_1) * (ctrl_1 + ctrl_2)) / n_total
                        exp_3 = ((total_minus_obs + ctrl_2) * (obs + total_minus_obs)) / n_total
                        exp_4 = ((total_minus_obs + ctrl_2) * (ctrl_1 + ctrl_2)) / n_total

                        c2_stat = (np.abs(obs - exp_1) - 0.5) ** 2 / exp_1 + (np.abs(ctrl_1 - exp_2) - 0.5) ** 2 / exp_2 + (
                                np.abs(total_minus_obs - exp_3) - 0.5) ** 2 / exp_3 + (
                                          np.abs(ctrl_2 - exp_4) - 0.5) ** 2 / exp_4
                        rdf['Pval'], rdf['Type'] = chi2.sf(c2_stat, df=1), label
                        return rdf[['track_id', 'track_name', 'giggle_score', 'OR', 'Pval', 'Type']]

                    comb = pd.concat([process_unique(rua, 'Unique A'), process_unique(rub, 'Unique B')], ignore_index=True)
                    comb['Log2OR'] = np.log2(comb['OR'].replace(0, 0.001))
                    comb = add_fdr_qvalues(comb, pval_col='Pval')

                    m_df = load_database_mapping(map_path)
                    if m_df.index.name == 'track_id':
                        m_df = m_df.reset_index()
                    final_unique_df = merge_track_metadata(comb, m_df)

                    st.session_state['t_res_u'] = final_unique_df.copy()
                    st.session_state['tab2_u_executed'] = True
                    st.session_state['download_archive']["tab2_p2"]["table"] = final_unique_df.copy()

                    pbar.progress(100, text="Finalizing results...")
                    pbar.empty()

                except subprocess.CalledProcessError as e:
                    st.error(f"🚨 Rust Backend Crashed!\n\n**Error Code:** {e.returncode}\n**Details:** {e.stderr}")
                except Exception as e:
                    st.error(f"UI/Python Error: {e}")

            # --- PART 2 DISPLAY ---
            if st.session_state.get('tab2_u_executed') and 't_res_u' in st.session_state:
                try:
                    end_time = time.time()
                    run_time = end_time - start_time_u
                    st.info(f"Execution Time: {run_time:.2f} seconds")

                    df_u = st.session_state['t_res_u'].copy()

                    if df_u.empty:
                        st.error("🚨 **0 Overlaps Found!**")
                    else:
                        df_u, detailed_label_u = render_factor_grouping_controls(
                            df_u, key_prefix="t2_unique_detail", database_name=sel_db_t
                        )
                        if df_u.empty:
                            st.warning("No tracks remain after the factor/annotation filters.")

                        if selected_organs_t is not None and 'broad_organ' in df_u.columns and len(selected_organs_t) > 0:
                            df_u['broad_organ'] = df_u['broad_organ'].replace(
                                to_replace=r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan, regex=True)
                            if not (len(selected_organs_t) == 1 and selected_organs_t[0] == "ALL"):
                                df_u = df_u[df_u['broad_organ'].isin(selected_organs_t)]
                            if df_u.empty:
                                st.error("🚨 All tracks have been filtered out!")
                                st.stop()

                        candidate_cols_u = [c for c in df_u.columns if
                                            c.lower() in ['cell_type', 'cell_line', 'tissue', 'broad_organ', 'factor',
                                                          'ontology', 'biosample_type']]
                        for c in candidate_cols_u:
                            df_u[c] = df_u[c].replace(to_replace=r'(?i)^\s*(none|unknown|nan|na|null|-|)\s*$', value=np.nan,
                                                      regex=True)

                        col_map_u = {c.lower(): c for c in df_u.columns}
                        plot_label_u = detailed_label_u

                        if plot_label_u == 'track_name' and 'factor' in col_map_u and not (
                                df_u[col_map_u['factor']].astype(str).isin(["None", "Unknown", "nan", "NaN", ""])).all():
                            plot_label_u = col_map_u['factor']
                        elif 'cell_type' in col_map_u:
                            plot_label_u = col_map_u['cell_type']
                        elif 'cell_line' in col_map_u:
                            plot_label_u = col_map_u['cell_line']
                        elif 'ontology' in col_map_u:
                            plot_label_u = col_map_u['ontology']
                        elif 'tissue' in col_map_u:
                            plot_label_u = col_map_u['tissue']

                        if plot_label_u != 'track_name':
                            df_u[plot_label_u] = df_u[plot_label_u].fillna("Unannotated / Other")

                        st.subheader("📋 Raw Differential Track Results")
                        base_cols_u = [plot_label_u, 'broad_organ', 'Tissue', 'Cell_Type', 'track_name', 'Type', 'OR',
                                       'Log2OR', 'Pval', 'FDR_qval']
                        cols_to_show_u = [c for c in base_cols_u if c in df_u.columns]

                        st.dataframe(df_u[cols_to_show_u].sort_values('Pval').head(1000).style.format(
                            {'Pval': '{:.2e}', 'FDR_qval': '{:.2e}', 'Log2OR': '{:.4f}', 'OR': '{:.4f}'}), width="stretch")

                        stats_u = df_u.groupby(plot_label_u, dropna=False)['track_id'].count()
                        df_t_u = df_u[df_u[plot_label_u].isin(stats_u[stats_u >= min_samp_t].index)]

                        sorted_medians_u = df_t_u.groupby(plot_label_u)['Log2OR'].median().sort_values(ascending=False)

                        if len(sorted_medians_u) > 40:
                            top_tail_u = sorted_medians_u.head(20)
                            bottom_tail_u = sorted_medians_u.tail(20)
                            ord_u = pd.Index(list(top_tail_u.index) + list(bottom_tail_u.index))
                        else:
                            ord_u = sorted_medians_u.index

                        df_plot_u = df_t_u[df_t_u[plot_label_u].isin(ord_u)]

                        if not df_plot_u.empty:
                            st.divider()
                            st.subheader("🌐 Part 2: Differential Feature Discovery Profile")

                            h_data_u = ['giggle_score', 'Pval', 'FDR_qval']
                            for c in ['Ontology', 'Tissue', 'Factor', 'Cell_Type', 'Cell_line', 'broad_organ']:
                                if c in df_plot_u.columns and c != plot_label_u:
                                    h_data_u.append(c)

                            color_map = {'Unique A': '#636EFA', 'Unique B': '#EF553B'}

                            max_tracks_u = df_plot_u.groupby(plot_label_u)['track_id'].count().max()
                            is_agg_u = max_tracks_u > 1

                            chart_height_u = max(700, len(ord_u) * 52)

                            if is_agg_u:
                                fig_u = px.box(df_plot_u, x='Log2OR', y=plot_label_u, color='Type',
                                               category_orders={plot_label_u: list(ord_u)},
                                               color_discrete_map=color_map,
                                               hover_data=h_data_u, template='simple_white',
                                               height=chart_height_u, points=False)
                                fig_u = add_bordered_boxplot_points(
                                    fig_u, df_plot_u, x='Log2OR', y=plot_label_u,
                                    category_order=list(ord_u),
                                )
                            else:
                                fig_u = px.bar(df_plot_u, x='Log2OR', y=plot_label_u, color='Type', barmode='group',
                                               category_orders={plot_label_u: list(ord_u)},
                                               color_discrete_map=color_map,
                                               hover_data=h_data_u, orientation='h', template='simple_white',
                                               height=chart_height_u,
                                               text='Log2OR')

                                for trace in fig_u.data:
                                    trace.marker.line.color = 'rgba(0,0,0,0.8)'
                                    trace.marker.line.width = 1
                                    if hasattr(trace, 'texttemplate'):
                                        trace.texttemplate = '%{x:.4f}'
                                        trace.textposition = 'outside'
                                        trace.textfont = dict(color='black', size=12)

                            fig_u.add_vline(x=0, line_dash="dash", line_color="red", line_width=2)

                            fig_u.update_layout(
                                showlegend=bool(is_agg_u),
                                boxmode='group',
                                boxgap=0.12, boxgroupgap=0.04,
                                bargap=0.3,
                                yaxis={'autorange': True, 'showgrid': False},
                                font=dict(size=18),
                                xaxis={
                                    'side': 'top',
                                    'showgrid': True,
                                    'gridwidth': 1,
                                    'gridcolor': "rgba(200, 200, 200, 0.4)",
                                },
                                margin=dict(l=150, t=80, b=20, r=80)
                            )

                            fig_u.update_xaxes(tickfont=dict(size=17), title_font=dict(size=19))
                            fig_u.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))

                            if len(ord_u) < 60:
                                for i in range(len(ord_u) - 1):
                                    fig_u.add_hline(y=i + 0.5, line_width=2, line_color="rgba(128, 128, 128, 0.08)",
                                                    layer="below")
                                for i in range(0, len(ord_u), 2):
                                    fig_u.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.04)",
                                                    layer="below", line_width=0)
                            else:
                                for i in range(0, len(ord_u), 2):
                                    fig_u.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="rgba(128, 128, 128, 0.04)",
                                                    layer="below", line_width=0)
                                fig_u.update_yaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.08)", gridwidth=1)

                            st.session_state['download_archive']["tab2_p2"]["table"] = df_plot_u.copy()
                            st.session_state['download_archive']["tab2_p2"]["plot"] = fig_u

                            with st.container(height=700):
                                st.plotly_chart(
                                    apply_black_plot_text(fig_u),
                                    width="stretch",
                                    key="t2_part2_plot_fast",
                                )
                except Exception as e:
                    st.error(f"UI Error Part 2: {e}")
