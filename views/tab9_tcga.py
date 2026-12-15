# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import mannwhitneyu
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from utils import add_fdr_qvalues
from config import application_resource_path
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_shell import render_plotly_figure_downloads
from peaksig.usage_metrics import UsageRun


TCGA_EXPRESSION_PATH = application_resource_path("tcga_expression")
TCGA_SURVIVAL_PATH = application_resource_path("tcga_survival")

TCGA_CLINICAL_TITLE_FONT_SIZE = 20
TCGA_CLINICAL_AXIS_TITLE_FONT_SIZE = 18
TCGA_CLINICAL_TICK_FONT_SIZE = 16
TCGA_CLINICAL_LEGEND_FONT_SIZE = 14
TCGA_CLINICAL_ANNOTATION_FONT_SIZE = 14


def _style_clinical_prognostic_figure(fig):
    """Apply readable, consistent typography to TCGA prognostic plots."""
    fig.update_layout(
        font=dict(size=TCGA_CLINICAL_TICK_FONT_SIZE),
        title_font=dict(size=TCGA_CLINICAL_TITLE_FONT_SIZE),
        legend=dict(
            font=dict(size=TCGA_CLINICAL_LEGEND_FONT_SIZE),
            title_font=dict(size=TCGA_CLINICAL_LEGEND_FONT_SIZE),
        ),
    )
    fig.update_xaxes(
        tickfont=dict(size=TCGA_CLINICAL_TICK_FONT_SIZE),
        title_font=dict(size=TCGA_CLINICAL_AXIS_TITLE_FONT_SIZE),
    )
    fig.update_yaxes(
        tickfont=dict(size=TCGA_CLINICAL_TICK_FONT_SIZE),
        title_font=dict(size=TCGA_CLINICAL_AXIS_TITLE_FONT_SIZE),
    )
    for annotation in fig.layout.annotations or ():
        annotation.font = annotation.font or {}
        annotation.font.size = TCGA_CLINICAL_ANNOTATION_FONT_SIZE
    for trace in fig.data:
        if getattr(trace, "mode", None) == "text":
            trace.textfont = trace.textfont or {}
            trace.textfont.size = TCGA_CLINICAL_ANNOTATION_FONT_SIZE
    return fig


@st.cache_resource(show_spinner=False)
def get_cached_gene_index_tcga():
    try:
        parquet_path = TCGA_EXPRESSION_PATH
        if not os.path.exists(parquet_path):
            return None, None

        import pyarrow.parquet as pq
        schema = pq.read_schema(parquet_path)
        cleaned_cols = [str(c).strip().replace('"', '').replace("'", "") for c in schema.names]
        meta_cols = {'Sample_Barcode', 'Cohort', 'Type'}
        gene_list = sorted([col for col in cleaned_cols if col not in meta_cols])
        return gene_list, set(gene_list)
    except Exception:
        return None, None


@st.cache_data(show_spinner=False)
def get_cached_tcga_cohorts():
    """Return TCGA cohorts containing at least one tumor expression sample."""
    try:
        cohort_frame = pd.read_parquet(
            TCGA_EXPRESSION_PATH,
            columns=['Cohort', 'Type'],
        )
        tumor_mask = cohort_frame['Type'].astype(str).str.upper().str.contains("TUMOR|T", na=False)
        return sorted(cohort_frame.loc[tumor_mask, 'Cohort'].dropna().astype(str).unique().tolist())
    except Exception:
        return []


def _pvalue_stars(p_value: float) -> str:
    """Return a significance symbol for a raw Mann–Whitney p-value."""
    if pd.isna(p_value) or p_value > 0.05:
        return ""
    if p_value <= 0.0001:
        return "****"
    if p_value <= 0.001:
        return "***"
    if p_value <= 0.01:
        return "**"
    return "*"


@st.cache_data(show_spinner=False)
def load_specific_gene_expression_tcga(target_gene: str):
    try:
        parquet_path = TCGA_EXPRESSION_PATH
        if not os.path.exists(parquet_path):
            return None

        cols = ['Sample_Barcode', 'Cohort', 'Type', target_gene]
        df_chunk = pd.read_parquet(parquet_path, columns=cols)
        return df_chunk
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_clinical_data_tcga(filepath: str):
    if os.path.exists(filepath):
        return pd.read_csv(filepath, sep='\t', index_col='bcr_patient_barcode')
    return None


def clear_km_cache():
    """Resets cached survival figures when stratification, cohort, or endpoints change."""
    st.session_state['t9_km_expr_fig'] = None
    st.session_state['t9_km_surv_fig'] = None


# =========================================================================
# --- TAB 9: PAN-CANCER EXPRESSION EXPLORER & SURVIVAL ANALYSIS ---
# =========================================================================
def render_tab9(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🧬 TCGA Expression Explorer")
            st.info(
                "Query any gene or transcription factor to visualize sample-level distributions across TCGA cohorts "
                "and assess clinical prognostic value using depth-normalized expression and clinical outcomes."
            )

        # Initialize download archive dictionary structures if not present
        if "download_archive" not in st.session_state:
            st.session_state["download_archive"] = {}
        if "tab9" not in st.session_state["download_archive"]:
            st.session_state["download_archive"]["tab9"] = {}

        # 1. RUNTIME VERIFICATION
        available_genes_list, available_genes_set = get_cached_gene_index_tcga()

        if available_genes_list is None:
            st.error(
                f"⚠️ TCGA expression data was not found at `{TCGA_EXPRESSION_PATH}`. "
                "Please verify the configured PeakSig database folder."
            )
        elif len(available_genes_list) == 0:
            st.warning("⚠️ No valid gene feature columns found in dataset matrix headers.")
        else:
            st.subheader("🔍 Instant Gene Lookup Engine")

            if "t9_gene_text_search" not in st.session_state:
                st.session_state["t9_gene_text_search"] = st.session_state.pop(
                    "t9_persistent_search_str",
                    "ASCL1",
                )

            available_tcga_cohorts = get_cached_tcga_cohorts()
            gene_input_col, cohort_input_col = st.columns([1, 1.6])
            search_input = gene_input_col.text_input(
                "Type a HUGO Gene Symbol (e.g., ASCL1, NEUROD1, MYC):",
                key="t9_gene_text_search",
                help="Enter a HUGO gene symbol to inspect its expression across TCGA cohorts."
            ).strip().upper()
            selected_tcga_cohorts = cohort_input_col.multiselect(
                "Tumor types to include",
                options=available_tcga_cohorts,
                default=available_tcga_cohorts,
                key="t9_selected_cohorts",
                help=(
                    "Select the TCGA cohorts included in the expression statistics and plot; "
                    "all cohorts are selected by default."
                ),
            )

            search_gene = None

            if search_input:
                if search_input in available_genes_set:
                    search_gene = search_input
                    st.session_state['tab9_executed'] = True
                else:
                    st.warning(f"⚠️ '{search_input}' not found in the expression dataset.")
                    close_matches = [g for g in available_genes_list if search_input in g][:5]
                    if close_matches:
                        st.caption(f"Did you mean one of these?: {', '.join(close_matches)}")

            if search_gene and not selected_tcga_cohorts:
                st.warning("Select at least one tumor type to display TCGA expression results.")
                search_gene = None

            # 2. RESULTS DISPLAY BLOCK
            if st.session_state.get('tab9_executed') and search_gene:
                plot_signature = (search_gene, tuple(selected_tcga_cohorts))
                if st.session_state.get('t9_plot_signature') != plot_signature:
                    try:
                        df_samples = load_specific_gene_expression_tcga(search_gene)

                        if df_samples is not None:
                            plot_df = df_samples.copy()
                            plot_df.rename(columns={search_gene: 'Expression'}, inplace=True)
                            plot_df['Expression'] = pd.to_numeric(plot_df['Expression'], errors='coerce')
                            plot_df = plot_df.dropna(subset=['Expression'])
                            plot_df = plot_df[
                                plot_df['Cohort'].astype(str).isin(selected_tcga_cohorts)
                            ].copy()

                            unique_cohorts = sorted(plot_df['Cohort'].unique())
                            cohort_stats = []

                            for cohort in unique_cohorts:
                                cohort_data = plot_df[plot_df['Cohort'] == cohort]
                                tumor_vals = cohort_data[
                                    cohort_data['Type'].str.upper().str.contains("TUMOR|T", na=False)
                                ]['Expression'].values
                                normal_vals = cohort_data[
                                    cohort_data['Type'].str.upper().str.contains("NORMAL|N", na=False)
                                ]['Expression'].values

                                if len(tumor_vals) > 0 and len(normal_vals) > 0:
                                    _, p_val = mannwhitneyu(tumor_vals, normal_vals, alternative='two-sided')
                                    cohort_stats.append({
                                        'Cohort': cohort, 'Pval': p_val,
                                        'n_norm': len(normal_vals), 'n_tum': len(tumor_vals)
                                    })
                                else:
                                    cohort_stats.append({
                                        'Cohort': cohort, 'Pval': np.nan,
                                        'n_norm': len(normal_vals), 'n_tum': len(tumor_vals)
                                    })

                            stats_df = pd.DataFrame(cohort_stats)
                            stats_df = add_fdr_qvalues(stats_df, pval_col='Pval')

                            cohort_labels_map = {}
                            significant_cohorts = set()

                            for _, row in stats_df.iterrows():
                                c = row['Cohort']
                                p = row['Pval']
                                q = row.get('FDR_qval', 1.0)

                                if pd.notna(p):
                                    if q < 0.001 or p < 0.001:
                                        label_suffix = f"<br><sup>q < 0.001 ***</sup>"
                                        significant_cohorts.add(c)
                                    elif q < 0.05 or p < 0.05:
                                        label_suffix = f"<br><sup>q = {q:.3f} *</sup>"
                                        significant_cohorts.add(c)
                                    else:
                                        label_suffix = f"<br><sup>p = {p:.2f} (ns)</sup>"
                                else:
                                    label_suffix = f"<br><sup>N={int(row['n_norm'])} / T={int(row['n_tum'])}</sup>"

                                cohort_labels_map[c] = f"{c}{label_suffix}"

                            plot_df['X_Axis_Group'] = plot_df['Cohort'].map(cohort_labels_map)
                            x_order = [cohort_labels_map[c] for c in unique_cohorts]

                            # Vectorized categorization
                            is_tumor = plot_df['Type'].astype(str).str.upper().str.contains("TUMOR|T")
                            is_sig = plot_df['Cohort'].isin(significant_cohorts)

                            conditions = [
                                is_tumor & is_sig,
                                (~is_tumor) & is_sig,
                                is_tumor & (~is_sig),
                                (~is_tumor) & (~is_sig)
                            ]
                            choices = [
                                "Tumor (Significant)",
                                "Normal (Significant)",
                                "Tumor (Non-Significant)",
                                "Normal (Non-Significant)"
                            ]
                            plot_df['Color_Group'] = np.select(conditions, choices, default="Unknown")

                            color_discrete_map = {
                                "Tumor (Significant)": "#FF0000",
                                "Normal (Significant)": "#00FF00",
                                "Tumor (Non-Significant)": "#FFC0CB",
                                "Normal (Non-Significant)": "#C1E1C1"
                            }

                            raw_cohort_x_pos = {cohort: i for i, cohort in enumerate(unique_cohorts)}
                            cohort_x_pos = {lbl: i for i, lbl in enumerate(x_order)}
                            base_x = plot_df['X_Axis_Group'].map(cohort_x_pos).to_numpy()

                            np.random.seed(42)
                            jitter = np.random.uniform(-0.08, 0.08, size=len(plot_df))
                            offset = np.where(is_tumor, 0.18, -0.18)
                            plot_df['plot_x'] = base_x + offset + jitter

                            fig_gepia_t9 = go.Figure()

                            # Draw narrow tumor/normal distributions behind the sample points.
                            # A 0.34 alpha leaves the boxes 66% transparent so dense point clouds
                            # remain the primary visual layer.
                            box_styles = (
                                (False, "Normal", -0.18, "rgba(44,160,44,0.34)", "#238B45"),
                                (True, "Tumor", 0.18, "rgba(214,39,40,0.34)", "#B91C1C"),
                            )
                            for cohort_name, cohort_position in raw_cohort_x_pos.items():
                                cohort_mask = plot_df['Cohort'].eq(cohort_name)
                                for tumor_state, type_label, type_offset, fill_color, line_color in box_styles:
                                    box_values = plot_df.loc[
                                        cohort_mask & is_tumor.eq(tumor_state), 'Expression'
                                    ].dropna()
                                    if box_values.empty:
                                        continue
                                    box_center = cohort_position + type_offset
                                    fig_gepia_t9.add_trace(go.Box(
                                        x=np.repeat(box_center, len(box_values)),
                                        y=box_values,
                                        width=0.22,
                                        name=f"{type_label} distribution",
                                        boxpoints=False,
                                        fillcolor=fill_color,
                                        line=dict(color=line_color, width=1),
                                        whiskerwidth=0.55,
                                        hoverinfo="skip",
                                        showlegend=False,
                                    ))

                            for c_group, c_hex in color_discrete_map.items():
                                sub_grp = plot_df[plot_df['Color_Group'] == c_group]
                                if not sub_grp.empty:
                                    fig_gepia_t9.add_trace(go.Scattergl(
                                        x=sub_grp['plot_x'],
                                        y=sub_grp['Expression'],
                                        mode='markers',
                                        name=c_group,
                                        marker=dict(size=4.5, color=c_hex, opacity=0.75),
                                        customdata=np.stack(
                                            (sub_grp['Sample_Barcode'], sub_grp['Cohort'], sub_grp['Type']), axis=-1
                                        ),
                                        hovertemplate="<b>Sample:</b> %{customdata[0]}<br><b>Cohort:</b> %{customdata[1]} (%{customdata[2]})<br><b>Expression:</b> %{y:.2f}<extra></extra>"
                                    ))

                            for idx in range(len(unique_cohorts)):
                                if idx % 2 == 0:
                                    fig_gepia_t9.add_vrect(
                                        x0=idx - 0.5, x1=idx + 0.5,
                                        fillcolor="rgba(128,128,128,0.03)",
                                        layer="below", line_width=0
                                    )

                            # Subtle cohort boundaries make adjacent point columns easier to scan.
                            for boundary in np.arange(0.5, len(unique_cohorts) - 0.5, 1.0):
                                fig_gepia_t9.add_shape(
                                    type="line",
                                    x0=boundary,
                                    x1=boundary,
                                    xref="x",
                                    y0=0,
                                    y1=1,
                                    yref="paper",
                                    line=dict(color="rgba(71,85,105,0.30)", width=0.8),
                                    layer="below",
                                )

                            expression_min = float(plot_df['Expression'].min())
                            expression_max = float(plot_df['Expression'].max())
                            expression_span = max(1.0, expression_max - expression_min)
                            for _, stat_row in stats_df.iterrows():
                                stars = _pvalue_stars(stat_row['Pval'])
                                cohort_name = str(stat_row['Cohort'])
                                if not stars or cohort_name not in raw_cohort_x_pos:
                                    continue
                                cohort_values = plot_df.loc[
                                    plot_df['Cohort'].eq(cohort_name), 'Expression'
                                ].dropna()
                                if cohort_values.empty:
                                    continue
                                cohort_position = raw_cohort_x_pos[cohort_name]
                                line_y = float(cohort_values.max()) + (0.035 * expression_span)
                                fig_gepia_t9.add_shape(
                                    type="line",
                                    x0=cohort_position - 0.30,
                                    x1=cohort_position + 0.30,
                                    xref="x",
                                    y0=line_y,
                                    y1=line_y,
                                    yref="y",
                                    line=dict(color="#334155", width=1),
                                    layer="above",
                                )
                                fig_gepia_t9.add_annotation(
                                    x=cohort_position,
                                    y=line_y + (0.018 * expression_span),
                                    xref="x",
                                    yref="y",
                                    text=f"<b>{stars}</b>",
                                    showarrow=False,
                                    font=dict(size=12, color="#111827"),
                                    xanchor="center",
                                    yanchor="bottom",
                                )

                            fig_gepia_t9.update_layout(
                                title=dict(
                                    text=f"<b>{search_gene}</b> Expression Across TCGA Cohorts",
                                    font=dict(size=14)
                                ),
                                template='simple_white',
                                height=620,
                                showlegend=True,
                                legend=dict(
                                    title_text="Differential Status",
                                    orientation="h",
                                    yanchor="bottom",
                                    y=1.02,
                                    xanchor="right",
                                    x=1
                                ),
                                xaxis=dict(
                                    tickmode='array',
                                    tickvals=list(range(len(x_order))),
                                    ticktext=x_order,
                                    tickangle=-45,
                                    showgrid=False,
                                    range=[-0.5, len(x_order) - 0.5],
                                ),
                                yaxis=dict(
                                    title=f"{search_gene} log2(CPM + 1)",
                                    showgrid=True,
                                    gridcolor="rgba(128, 128, 128, 0.08)",
                                    range=[
                                        0 if expression_min >= 0 else expression_min,
                                        expression_max + (0.12 * expression_span),
                                    ],
                                ),
                                margin=dict(l=50, r=20, t=40, b=120)
                            )

                            # Save uniquely to avoid collisions with survival plots
                            st.session_state['download_archive']["tab9"]["pancancer_plot"] = fig_gepia_t9
                            st.session_state['download_archive']["tab9"]["table"] = plot_df
                            st.session_state['t9_active_gene'] = search_gene
                            st.session_state['t9_plot_signature'] = plot_signature

                            # Clear downstream survival results when the gene changes
                            clear_km_cache()

                    except Exception as e:
                        import traceback
                        st.error(f"🚨 Pipeline failure handling expression layout: {e}")
                        st.code(traceback.format_exc())

                # 3. RENDER PAN-CANCER STRIP PLOT
                if st.session_state['download_archive']["tab9"].get("pancancer_plot") is not None:
                    st.markdown(
                        "Detailed sample-level distributions across TCGA cohorts. "
                        "Cohorts with statistically significant shifts (**Mann-Whitney U**, FDR $q < 0.05$) "
                        "are highlighted in **Opaque Red/Green**, while non-significant changes are visual-muted."
                    )
                    st.caption(
                        f"Visualizing expression profile for: **{st.session_state.get('t9_active_gene', search_gene)}**")

                    with st.container(height=670):
                        st.plotly_chart(
                            apply_black_plot_text(
                                st.session_state['download_archive']["tab9"]["pancancer_plot"]
                            ),
                            width="stretch",
                            key="t9_gepia_canvas"
                        )

                    st.markdown(
                        """
**Significance thresholds**

- `*` (**P ≤ 0.05**): Statistically significant.
- `**` (**P ≤ 0.01**): Moderately or highly significant.
- `***` (**P ≤ 0.001**): Very highly significant.
- `****` (**P ≤ 0.0001**): Extremely significant.
                        """
                    )

                    pan_cancer_fig = st.session_state['download_archive']["tab9"]["pancancer_plot"]
                    render_plotly_figure_downloads(
                        pan_cancer_fig,
                        file_stem=(
                            f"TCGA_{st.session_state.get('t9_active_gene', search_gene)}_PanCancer_Expression"
                        ),
                        key_prefix="t9_pancancer_expression",
                        width=1400,
                        height=650,
                    )

                    # 4. SURVIVAL ANALYSIS INTEGRATION
                    st.divider()
                    st.subheader(
                        f"⏳ Clinical Prognostic Value of {st.session_state.get('t9_active_gene', search_gene)}")

                    cdr_path = TCGA_SURVIVAL_PATH
                    clinical_df = load_clinical_data_tcga(cdr_path)

                    if clinical_df is not None:
                        expr_df = st.session_state['download_archive']["tab9"]["table"].copy()
                        tumor_df = expr_df[expr_df['Type'].str.upper().str.contains("TUMOR|T", na=False)].copy()
                        tumor_df['patient_barcode'] = tumor_df['Sample_Barcode'].astype(str).str[:12]

                        col_surv1, col_surv2, col_surv3 = st.columns(3)
                        available_cohorts = sorted(tumor_df['Cohort'].unique())

                        selected_cohort = col_surv1.selectbox(
                            "Select TCGA Cohort",
                            options=available_cohorts,
                            key="t9_cohort_sel",
                            on_change=clear_km_cache,
                            help="TCGA cancer cohort used for the survival analysis."
                        )
                        survival_metric = col_surv2.selectbox(
                            "Survival Endpoint",
                            options=[
                                "OS (Overall Survival)",
                                "PFI (Progression-Free Interval)",
                                "DSS (Disease-Specific Survival)"
                            ],
                            key="t9_surv_metric",
                            on_change=clear_km_cache,
                            help="Clinical endpoint used to calculate the Kaplan–Meier curves."
                        )
                        stratification = col_surv3.radio(
                            "Stratification Method",
                            options=["Median Split", "Upper vs. Lower Quartile"],
                            key="t9_strat",
                            on_change=clear_km_cache,
                            help="Method used to divide tumors into high- and low-expression groups."
                        )

                        # Flexible column detection matching actual TSV column names
                        pfi_time = "DFI.time" if "DFI.time" in clinical_df.columns else "PFI.time"
                        metric_map = {
                            "OS (Overall Survival)": ("OS.time", "OS"),
                            "PFI (Progression-Free Interval)": (pfi_time, "PFI"),
                            "DSS (Disease-Specific Survival)": ("DSS.time", "DSS")
                        }

                        time_col, event_col = metric_map.get(survival_metric, (None, None))

                        if not time_col or time_col not in clinical_df.columns or event_col not in clinical_df.columns:
                            st.error(f"🚨 Required columns for '{survival_metric}' not found in `tcga_survival.tsv`.")
                        else:
                            run_km_analysis = st.button(
                                f"📈 Run Kaplan-Meier Analysis for {selected_cohort}",
                                key="t9_run_km",
                                type="primary",
                            )
                            st.warning(
                                "For more detailed survival analysis options please visit SurvSig: "
                                "[https://survsig.hcemm.eu/](https://survsig.hcemm.eu/)"
                            )
                            if run_km_analysis:
                                with (
                                    st.spinner(
                                        f"Calculating {survival_metric.split(' ')[0]} survival curves for {selected_cohort}..."
                                    ),
                                    UsageRun("tcga") as usage_run,
                                ):
                                    cohort_expr = tumor_df[tumor_df['Cohort'] == selected_cohort]
                                    merged_df = cohort_expr.join(
                                        clinical_df[[time_col, event_col]],
                                        on='patient_barcode',
                                        how='inner'
                                    )
                                    merged_df = merged_df.dropna(subset=[time_col, event_col, 'Expression'])

                                    if len(merged_df) < 10:
                                        usage_run.skip()
                                        st.error(
                                            f"🚨 Not enough overlapping patients with survival data in {selected_cohort} (n={len(merged_df)}).")
                                    else:
                                        merged_df['Time_Months'] = merged_df[time_col] / 30.4375

                                        # Stratification
                                        if stratification == "Median Split":
                                            cutoff = merged_df['Expression'].median()
                                            cutoff_low = None

                                            high_mask = merged_df['Expression'] > cutoff
                                            low_mask = merged_df['Expression'] <= cutoff

                                            if high_mask.sum() == 0 or low_mask.sum() == 0:
                                                ranks = merged_df['Expression'].rank(method='first')
                                                median_rank = len(merged_df) / 2.0
                                                merged_df['Group'] = np.where(ranks > median_rank, 'High', 'Low')
                                                cutoff = merged_df[merged_df['Group'] == 'High']['Expression'].min()
                                            else:
                                                merged_df['Group'] = np.where(merged_df['Expression'] > cutoff, 'High',
                                                                              'Low')

                                            km_analysis_df = merged_df.copy()

                                        else:  # Upper vs Lower Quartile
                                            q75 = merged_df['Expression'].quantile(0.75)
                                            q25 = merged_df['Expression'].quantile(0.25)
                                            cutoff = q75
                                            cutoff_low = q25

                                            if q75 == q25:
                                                ranks = merged_df['Expression'].rank(method='first')
                                                top_rank = len(merged_df) * 0.75
                                                bot_rank = len(merged_df) * 0.25
                                                merged_df['Group'] = np.where(
                                                    ranks > top_rank, 'High',
                                                    np.where(ranks <= bot_rank, 'Low', 'Middle')
                                                )
                                            else:
                                                merged_df['Group'] = np.where(
                                                    merged_df['Expression'] >= q75, 'High',
                                                    np.where(merged_df['Expression'] <= q25, 'Low', 'Middle')
                                                )

                                            km_analysis_df = merged_df[merged_df['Group'] != 'Middle'].copy()

                                        group_high = km_analysis_df[km_analysis_df['Group'] == 'High']
                                        group_low = km_analysis_df[km_analysis_df['Group'] == 'Low']

                                        if len(group_high) == 0 or len(group_low) == 0:
                                            usage_run.skip()
                                            st.warning("⚠️ Stratification resulted in empty groups.")
                                        else:
                                            kmf_high = KaplanMeierFitter()
                                            kmf_low = KaplanMeierFitter()

                                            kmf_high.fit(
                                                group_high['Time_Months'],
                                                event_observed=group_high[event_col],
                                                label='High'
                                            )
                                            kmf_low.fit(
                                                group_low['Time_Months'],
                                                event_observed=group_low[event_col],
                                                label='Low'
                                            )

                                            results = logrank_test(
                                                group_high['Time_Months'], group_low['Time_Months'],
                                                event_observed_A=group_high[event_col],
                                                event_observed_B=group_low[event_col]
                                            )
                                            pval = results.p_value

                                            cph_df = km_analysis_df[['Time_Months', event_col, 'Group']].copy()
                                            cph_df['Group_Num'] = np.where(cph_df['Group'] == 'High', 1, 0)

                                            try:
                                                cph = CoxPHFitter()
                                                cph.fit(
                                                    cph_df[['Time_Months', event_col, 'Group_Num']],
                                                    duration_col='Time_Months',
                                                    event_col=event_col
                                                )
                                                hr = cph.hazard_ratios_['Group_Num']
                                                ci_lower = np.exp(cph.confidence_intervals_.iloc[0, 0])
                                                ci_upper = np.exp(cph.confidence_intervals_.iloc[0, 1])
                                                hr_text = f"HR = {hr:.2f} ({ci_lower:.2f}-{ci_upper:.2f})"
                                            except Exception:
                                                hr_text = "HR = N/A"

                                            # PLOT 1: Expression Strip (with Middle in Grey)
                                            strat_color_map = {
                                                'High': '#D62728',
                                                'Low': '#1F77B4',
                                                'Middle': '#94A3B8'
                                            }

                                            fig_expr = px.strip(
                                                merged_df,
                                                x=np.zeros(len(merged_df)),
                                                y='Expression',
                                                color='Group',
                                                category_orders={'Group': ['High', 'Middle',
                                                                           'Low'] if stratification != "Median Split" else [
                                                    'High', 'Low']},
                                                color_discrete_map=strat_color_map,
                                                title=f"Expression Stratification: {search_gene}"
                                            )
                                            fig_expr.update_traces(
                                                marker=dict(size=10, opacity=0.85, line=dict(width=0.8, color='black')),
                                                jitter=0.5
                                            )

                                            if cutoff is not None:
                                                fig_expr.add_hline(
                                                    y=cutoff, line_dash="dash", line_color="#D62728", line_width=1.5,
                                                    annotation_text="Q75" if stratification != "Median Split" else "Median",
                                                    annotation_position="top left",
                                                    annotation_font=dict(
                                                        size=TCGA_CLINICAL_ANNOTATION_FONT_SIZE,
                                                        color="#D62728",
                                                    )
                                                )
                                            if cutoff_low is not None:
                                                fig_expr.add_hline(
                                                    y=cutoff_low, line_dash="dash", line_color="#1F77B4",
                                                    line_width=1.5,
                                                    annotation_text="Q25",
                                                    annotation_position="bottom left",
                                                    annotation_font=dict(
                                                        size=TCGA_CLINICAL_ANNOTATION_FONT_SIZE,
                                                        color="#1F77B4",
                                                    )
                                                )

                                            fig_expr.update_layout(
                                                boxmode='overlay',
                                                xaxis=dict(showticklabels=False, title="", showgrid=False,
                                                           zeroline=False),
                                                yaxis=dict(title=f"{search_gene} log2(CPM+1)", showgrid=True,
                                                           gridcolor="rgba(128,128,128,0.2)"),
                                                template="simple_white",
                                                height=550,
                                                margin=dict(l=20, r=20, t=60, b=20),
                                                legend=dict(
                                                    title_text="Group",
                                                    orientation="h",
                                                    yanchor="bottom",
                                                    y=1.02,
                                                    xanchor="right",
                                                    x=1
                                                )
                                            )

                                            # PLOT 2: Kaplan-Meier + Number at Risk
                                            max_time = km_analysis_df['Time_Months'].max()
                                            tick_step = 40 if max_time > 100 else (20 if max_time > 50 else 10)
                                            time_ticks = np.arange(0, max_time + tick_step, tick_step)

                                            risk_high = [len(group_high[(group_high['Time_Months'] >= t)]) for t in
                                                         time_ticks]
                                            risk_low = [len(group_low[(group_low['Time_Months'] >= t)]) for t in
                                                        time_ticks]

                                            fig_surv = make_subplots(
                                                rows=2, cols=1,
                                                row_heights=[0.8, 0.2],
                                                vertical_spacing=0.1,
                                                shared_xaxes=True
                                            )

                                            fig_surv.add_trace(
                                                go.Scatter(x=kmf_high.timeline, y=kmf_high.survival_function_['High'],
                                                           mode='lines', name='High',
                                                           line=dict(color='#D62728', shape='hv', width=2)),
                                                row=1, col=1
                                            )
                                            fig_surv.add_trace(
                                                go.Scatter(x=kmf_low.timeline, y=kmf_low.survival_function_['Low'],
                                                           mode='lines', name='Low',
                                                           line=dict(color='#1F77B4', shape='hv', width=2)),
                                                row=1, col=1
                                            )

                                            censored_high = group_high[group_high[event_col] == 0]
                                            if not censored_high.empty:
                                                probs_high = kmf_high.survival_function_['High'].reindex(
                                                    censored_high['Time_Months'], method='pad')
                                                fig_surv.add_trace(
                                                    go.Scatter(x=censored_high['Time_Months'], y=probs_high,
                                                               mode='markers',
                                                               marker=dict(symbol='cross', color='#D62728', size=6),
                                                               showlegend=False), row=1, col=1)

                                            censored_low = group_low[group_low[event_col] == 0]
                                            if not censored_low.empty:
                                                probs_low = kmf_low.survival_function_['Low'].reindex(
                                                    censored_low['Time_Months'], method='pad')
                                                fig_surv.add_trace(
                                                    go.Scatter(x=censored_low['Time_Months'], y=probs_low,
                                                               mode='markers',
                                                               marker=dict(symbol='cross', color='#1F77B4', size=6),
                                                               showlegend=False), row=1, col=1)

                                            fig_surv.add_trace(
                                                go.Scatter(x=time_ticks, y=[1] * len(time_ticks), mode='text',
                                                           text=risk_high,
                                                           textposition='middle center',
                                                           textfont=dict(color='#D62728', size=11), showlegend=False),
                                                row=2, col=1
                                            )
                                            fig_surv.add_trace(
                                                go.Scatter(x=time_ticks, y=[0] * len(time_ticks), mode='text',
                                                           text=risk_low,
                                                           textposition='middle center',
                                                           textfont=dict(color='#1F77B4', size=11), showlegend=False),
                                                row=2, col=1
                                            )

                                            annotation_text = f"<b>{hr_text}</b><br><b>Logrank p = {pval:.2e}</b>"
                                            fig_surv.add_annotation(
                                                x=0.98, y=0.95, xref="paper", yref="paper",
                                                text=annotation_text, showarrow=False, xanchor='right',
                                                yanchor='top', font=dict(size=12)
                                            )

                                            fig_surv.update_layout(
                                                template="simple_white", height=550,
                                                margin=dict(l=20, r=20, t=40, b=20),
                                                legend=dict(title="Group", orientation="h", yanchor="bottom", y=1.02,
                                                            xanchor="center", x=0.5)
                                            )
                                            fig_surv.update_yaxes(title_text="Survival Probability", range=[0, 1.05],
                                                                  row=1, col=1)
                                            fig_surv.update_xaxes(title_text="", showticklabels=False, row=1, col=1)
                                            fig_surv.update_yaxes(
                                                tickvals=[0, 1], ticktext=['Low', 'High'],
                                                title_text="At Risk", range=[-0.5, 1.5], showgrid=False,
                                                zeroline=False, row=2, col=1
                                            )
                                            fig_surv.update_xaxes(title_text="Time (Months)", tickvals=time_ticks,
                                                                  row=2, col=1)

                                            _style_clinical_prognostic_figure(fig_expr)
                                            _style_clinical_prognostic_figure(fig_surv)

                                            # Save to session_state and isolated download archive keys
                                            st.session_state['t9_km_expr_fig'] = fig_expr
                                            st.session_state['t9_km_surv_fig'] = fig_surv
                                            st.session_state['t9_km_cohort'] = selected_cohort
                                            st.session_state['t9_km_endpoint'] = survival_metric.split(' ')[0]

                                            st.session_state['download_archive']["tab9"]["surv_plot"] = fig_surv
                                            st.session_state['download_archive']["tab9"]["strat_plot"] = fig_expr

                            # Render Survival Figures if present in session state
                            if st.session_state.get('t9_km_surv_fig') is not None:
                                col_plot1, col_plot2 = st.columns([1, 2])
                                col_plot1.plotly_chart(
                                    apply_black_plot_text(st.session_state['t9_km_expr_fig']),
                                    width="stretch",
                                    key="t9_expr_profile"
                                )
                                col_plot2.plotly_chart(
                                    apply_black_plot_text(st.session_state['t9_km_surv_fig']),
                                    width="stretch",
                                    key="t9_km_risk_plot"
                                )

                                c_gene = st.session_state.get('t9_active_gene', search_gene)
                                c_cohort = st.session_state.get('t9_km_cohort', 'Cohort')
                                c_endpoint = st.session_state.get('t9_km_endpoint', 'OS')
                                render_plotly_figure_downloads(
                                    st.session_state['t9_km_expr_fig'],
                                    file_stem=f"TCGA_{c_cohort}_{c_gene}_Stratification",
                                    key_prefix="t9_stratification",
                                    width=450,
                                    height=550,
                                )
                                render_plotly_figure_downloads(
                                    st.session_state['t9_km_surv_fig'],
                                    file_stem=f"TCGA_{c_cohort}_{c_gene}_{c_endpoint}_Survival",
                                    key_prefix="t9_survival",
                                    width=850,
                                    height=550,
                                )
                    else:
                        st.warning(f"⚠️ TCGA clinical data was not found at `{TCGA_SURVIVAL_PATH}`.")
