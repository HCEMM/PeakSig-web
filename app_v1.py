# =========================================================================
# --- MAIN STREAMLIT APPLICATION (PEAKSIG ENRICHMENT) ---
# =========================================================================
from pathlib import Path

import streamlit as st

from config import db_config_by_id
from peaksig.ui_shell import (
    apply_interface_theme,
    is_hybrid_interface,
    render_workflow_header,
    render_workflow_sidebar,
    restore_workflow_state,
    save_workflow_state,
)
from views.tab1_single import render_tab1
from views.tab3_multi import render_tab3
from views.tab4_pseudobulk import render_tab4
from views.tab5_genefilter import render_tab5
from views.tab6_liftover import render_tab6
from views.tab7_single_locus import render_tab7
from views.tab8_gwas import render_tab8
from views.tab9_tcga import render_tab9
from views.rsid_converter import render_rsid_converter
from views.manual import render_manual
from views.info_help import render_info_help
from views.landing import render_landing


st.set_page_config(
    page_title="PeakSig Enrichment",
    page_icon=Path(__file__).resolve().parent / "assets" / "branding" / "peaksig-logo-mark.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)


def initialize_application_state() -> None:
    if "download_archive" not in st.session_state:
        st.session_state["download_archive"] = {
            "tab1": {"table": None, "plot": None},
            "tab2_p1": {"table": None, "plot": None},
            "tab2_p2": {"table": None, "plot": None},
            "tab3": {"table": None, "plot": None},
            "tab4": {"table": None, "plot": None},
            "tab5": {"table": None, "plot": None},
            "tab6": {"table": None, "plot": None},
            "tab7": {"table": None, "plot_consistency": None, "plot_counts": None, "plot_jaccard": None},
            "tab8": {"table": None, "plot": None},
            "tab9": {"table": None, "plot": None},
        }

    for tab_key in [f"tab{i}_executed" for i in range(1, 10)] + ["tab2_g_executed", "tab2_u_executed"]:
        st.session_state.setdefault(tab_key, False)

    for key in [
        "mb_consensus_df",
        "mb_kmeans_fig",
        "mb_kmeans_fig_bin",
        "mb_kmeans_type",
        "mb_proto_fig",
        "mb_peaks_table",
        "mb_enrich_res",
    ]:
        st.session_state.setdefault(key, None)
    for key in ["mb_step1_done", "mb_step2_done", "mb_step3_done", "mb_step4_done"]:
        st.session_state.setdefault(key, False)
    for key in ["mb_s1_time", "mb_s2_time", "mb_s3_time", "mb_s4_time"]:
        st.session_state.setdefault(key, 0.0)

    for key in ["pb_log2_cpm_df", "pb_filtered_continuous", "pb_dual_fig"]:
        st.session_state.setdefault(key, None)
    for key in ["pb_step1_done", "pb_step2_done"]:
        st.session_state.setdefault(key, False)


def migrate_legacy_database_names() -> None:
    """Keep saved workflow state valid after reference database renames."""
    label_by_id = {database_id: entry["label"] for database_id, entry in db_config_by_id.items()}
    aliases = {
        "SCLC (H3K27ac)": label_by_id.get("sclc_cell_line"),
        "SCLC (cell line)": label_by_id.get("sclc_cell_line"),
        "Fetal Lung": label_by_id.get("fetal_lung"),
    }
    for key, value in list(st.session_state.items()):
        replacement = aliases.get(value) if isinstance(value, str) else None
        if replacement:
            st.session_state[key] = replacement


initialize_application_state()
apply_interface_theme(hybrid=is_hybrid_interface())

active_route = render_workflow_sidebar()
restore_workflow_state(active_route)
migrate_legacy_database_names()
render_workflow_header(active_route)
workflow_container = st.container(
    gap="xsmall" if active_route in {"region_enrichment", "multi_sample", "pseudobulk"} else "small",
)
workflow_renderers = {
    "home": render_landing,
    "region_enrichment": render_tab1,
    "gene_centric": render_tab5,
    "single_locus": render_tab7,
    "multi_sample": render_tab3,
    "pseudobulk": render_tab4,
    "gwas": render_tab8,
    "liftover": render_tab6,
    "rsid_converter": render_rsid_converter,
    "tcga": render_tab9,
    "manual": render_manual,
    "info_help": render_info_help,
}
workflow_renderers[active_route](workflow_container, show_header=False)
save_workflow_state(active_route)
