"""Streamlit integration for motif analyses in the Context Explorer."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import streamlit as st
from peaksig.heatmap_rendering import render_adaptive_heatmap
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_shell import persistent_file_uploader, render_plotly_figure_downloads

from peaksig.motif_plotting import (
    clustered_order,
    make_enrichment_bar,
    make_motif_heatmap,
    make_variant_categorical_heatmap,
)
from peaksig.motifs import (
    MOTIF_DATABASE_NAME,
    MOTIF_DATABASE_VERSION,
    MotifAnalysisError,
    ensure_minimum_region_width,
    generate_gc_length_matched_background,
    load_motif_catalog,
    motif_backend_status,
    motif_fraction_matrix,
    parse_bed_bytes,
    parse_variants,
    regions_from_ids,
    regions_to_bed,
    resolve_hg38_fasta,
    run_binary_motif_enrichment,
    run_score_motif_enrichment,
    scan_regions,
    score_variants,
)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_region_scan(
    region_ids: tuple[str, ...],
    motif_ids: tuple[str, ...],
    fasta_path: str,
    fpr: float,
    gc_matched: bool,
    background_n: int,
    random_seed: int,
    ncpus: int,
    background_bed: bytes | None = None,
    minimum_window_bp: int = 100,
):
    backgrounds = (
        ensure_minimum_region_width(parse_bed_bytes(background_bed), minimum_window_bp)
        if background_bed else None
    )
    original_regions = regions_from_ids(region_ids)
    resized_regions = ensure_minimum_region_width(original_regions, minimum_window_bp)
    result = scan_regions(
        resized_regions,
        motif_ids,
        fasta_path,
        fpr=fpr,
        gc_matched=gc_matched,
        background_n=background_n,
        random_seed=random_seed,
        ncpus=ncpus,
        background_regions=backgrounds,
    )
    result.settings["minimum_centered_window_bp"] = int(minimum_window_bp)
    result.settings["centered_window_regions"] = [
        original.region_id
        for original, resized in zip(original_regions, resized_regions)
        if original.length != resized.length
    ]
    return result


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_bed_scan(
    regions_bed: bytes,
    motif_ids: tuple[str, ...],
    fasta_path: str,
    fpr: float,
    gc_matched: bool,
    background_n: int,
    random_seed: int,
    ncpus: int,
    background_bed: bytes | None = None,
    minimum_window_bp: int = 100,
):
    backgrounds = (
        ensure_minimum_region_width(parse_bed_bytes(background_bed), minimum_window_bp)
        if background_bed else None
    )
    original_regions = parse_bed_bytes(regions_bed)
    resized_regions = ensure_minimum_region_width(original_regions, minimum_window_bp)
    result = scan_regions(
        resized_regions,
        motif_ids,
        fasta_path,
        fpr=fpr,
        gc_matched=gc_matched,
        background_n=background_n,
        random_seed=random_seed,
        ncpus=ncpus,
        background_regions=backgrounds,
    )
    result.settings["minimum_centered_window_bp"] = int(minimum_window_bp)
    result.settings["centered_window_regions"] = [
        original.region_id
        for original, resized in zip(original_regions, resized_regions)
        if original.length != resized.length
    ]
    return result


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_variant_scan(
    variant_bytes: bytes,
    filename: str,
    motif_ids: tuple[str, ...],
    fasta_path: str,
    flank: int,
    fpr: float,
    gc_matched: bool,
    background_n: int,
    random_seed: int,
    ncpus: int,
    substantial_delta: float,
):
    variants = parse_variants(variant_bytes, filename)
    return score_variants(
        variants,
        motif_ids,
        fasta_path,
        flank=flank,
        fpr=fpr,
        gc_matched=gc_matched,
        background_n=background_n,
        random_seed=random_seed,
        ncpus=ncpus,
        substantial_delta=substantial_delta,
    )


def _zip_tables(tables: dict[str, pd.DataFrame], settings: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, table in tables.items():
            archive.writestr(filename, table.to_csv(index=True))
        if settings is not None:
            archive.writestr("analysis_settings.json", json.dumps(settings, indent=2, default=str))
    return buffer.getvalue()


def _cluster_series(cluster_df: pd.DataFrame | None, region_ids: list[str]) -> pd.Series | None:
    if cluster_df is None or cluster_df.empty or not {"locus_id", "cluster"}.issubset(cluster_df.columns):
        return None
    groups = cluster_df.drop_duplicates("locus_id").set_index("locus_id")["cluster"].astype(str)
    groups = groups.reindex(region_ids)
    return groups if groups.notna().any() else None


def _uploaded_groups(uploaded, region_ids: list[str]) -> pd.Series | None:
    if uploaded is None:
        return None
    table = pd.read_csv(uploaded, sep=None, engine="python")
    if table.shape[1] < 2:
        raise MotifAnalysisError("The grouping table requires at least two columns: locus ID and group.")
    locus_col = "locus_id" if "locus_id" in table.columns else table.columns[0]
    group_col = "group" if "group" in table.columns else ("cluster" if "cluster" in table.columns else table.columns[1])
    return table.drop_duplicates(locus_col).set_index(locus_col)[group_col].astype(str).reindex(region_ids)


def _render_scan_controls(
    prefix: str,
    defaults: dict | None = None,
) -> tuple[float, bool, int, int, int]:
    defaults = defaults or {}
    with st.expander("Scanner threshold and reproducibility settings", expanded=False):
        cols = st.columns(3)
        fpr = cols[0].select_slider(
            "Motif-specific FPR",
            options=[0.1, 0.05, 0.01, 0.005, 0.001],
            value=float(defaults.get("fpr", 0.01)),
            key=f"{prefix}_fpr",
            help="GimmeMotifs calibrates a separate score threshold for each motif.",
        )
        background_n = int(cols[1].number_input(
            "Threshold background sequences", 500, 50000,
            int(defaults.get("background_n", 5000)), 500, key=f"{prefix}_background_n",
            help="Number of background sequences used to calibrate motif-specific score thresholds."
        ))
        ncpus = int(cols[2].number_input(
            "Worker processes", 1, 8, int(defaults.get("ncpus", 1)), 1, key=f"{prefix}_ncpus",
            help="Number of parallel processes used for motif scanning."
        ))
        cols2 = st.columns(2)
        gc_matched = cols2[0].checkbox(
            "GC-aware threshold background", bool(defaults.get("gc_matched", True)), key=f"{prefix}_gc",
            help="Match threshold-calibration sequences by GC content to reduce composition bias."
        )
        random_seed = int(cols2[1].number_input(
            "Random seed", 0, 2_147_483_647, int(defaults.get("random_seed", 42)), 1, key=f"{prefix}_seed",
            help="Seed used to reproduce threshold-background sampling."
        ))
    return float(fpr), bool(gc_matched), background_n, random_seed, ncpus


def _render_minimum_window_control(
    prefix: str,
    region_ids: list[str],
    default_value: int = 100,
) -> int:
    minimum_window = int(st.number_input(
        "Minimum centered sequence window (bp)",
        min_value=0,
        max_value=5000,
        value=int(default_value),
        step=10,
        key=f"{prefix}_minimum_window",
        help=(
            "Intervals shorter than this value are expanded symmetrically around their midpoint. "
            "Longer peaks are left unchanged; use 0 to scan the exact uploaded intervals. A 100 bp "
            "window is a practical local default for one-base loci and typical TF motifs."
        ),
    ))
    if minimum_window > 0:
        short_count = sum(region.length < minimum_window for region in regions_from_ids(region_ids))
        if short_count:
            st.caption(
                f"{short_count:,} of {len(region_ids):,} loci will be centered in {minimum_window:,} bp windows; "
                "all wider intervals remain unchanged."
            )
    return minimum_window


def _render_occurrence(
    region_ids: list[str],
    motif_ids: list[str],
    fasta_path: str,
    row_groups: pd.Series | None,
) -> None:
    st.markdown("#### Motif occurrence matrix")
    st.caption(
        "Scan the currently loaded loci on both DNA strands. Binary calls use motif-specific FPR thresholds; "
        "normalized scores retain the best match even when it is below that threshold."
    )
    fpr, gc_matched, background_n, seed, ncpus = _render_scan_controls("t8_motif_occ")
    minimum_window = _render_minimum_window_control("t8_motif_occ", region_ids)
    if st.button("Run motif scan", type="primary", key="t8_motif_occ_run", disabled=len(motif_ids) < 1):
        try:
            with st.spinner(f"Scanning {len(region_ids):,} regions with {len(motif_ids)} motifs…"):
                result = _cached_region_scan(
                    tuple(region_ids), tuple(motif_ids), fasta_path, fpr, gc_matched,
                    background_n, seed, ncpus, minimum_window_bp=minimum_window,
                )
            st.session_state["t8_motif_scan_result"] = result
            st.success(f"Scanned {len(result.binary):,} regions. Found {len(result.positions):,} significant motif matches.")
            if result.settings.get("too_short_regions"):
                st.warning(
                    f"{len(result.settings['too_short_regions']):,} regions were shorter than the longest selected motif; "
                    "their binary/count values are zero and normalized scores are missing."
                )
        except Exception as exc:
            st.error(f"Motif scan failed: {exc}")

    result = st.session_state.get("t8_motif_scan_result")
    if result is None:
        return
    if list(result.binary.index) != region_ids:
        st.warning("The displayed motif result belongs to an earlier locus matrix. Run the scan again to refresh it.")
    if int(result.settings.get("minimum_centered_window_bp", 0)) != minimum_window:
        st.warning("The centered sequence-window setting changed after this scan. Run the scan again to refresh the matrices.")
        return
    if not set(motif_ids).issubset(result.binary.columns):
        st.warning("The motif selection changed after this scan. Run the scan again to refresh the matrices.")
        return

    controls = st.columns([1.3, 1, 1, 1])
    mode = controls[0].selectbox("Matrix values", ["Binary occurrence", "Motif counts", "Normalized best score"], key="t8_motif_occ_mode", help="Choose whether each cell shows presence, hit count, or the best normalized motif score.")
    cluster_rows = controls[1].checkbox("Cluster rows", False, key="t8_motif_occ_cluster_rows", help="Reorder loci by hierarchical similarity across selected motifs.")
    cluster_columns = controls[2].checkbox("Cluster motifs", False, key="t8_motif_occ_cluster_cols", help="Reorder motifs by similarity across the displayed loci.")
    group_rows = controls[3].checkbox("Keep locus groups together", row_groups is not None, disabled=row_groups is None, key="t8_motif_occ_groups", help="Preserve existing locus-group blocks while ordering heatmap rows.")

    matrix = {
        "Binary occurrence": result.binary,
        "Motif counts": result.counts,
        "Normalized best score": result.scores,
    }[mode]
    matrix = matrix.loc[:, [column for column in motif_ids if column in matrix.columns]]
    max_rows = int(st.number_input("Maximum heatmap rows", 50, 20000, min(5000, max(50, len(matrix))), 50, key="t8_motif_occ_max_rows", help="Maximum number of loci rendered; complete scan matrices remain downloadable."))
    if len(matrix) > max_rows:
        ranking = matrix.fillna(0).max(axis=1).sort_values(ascending=False)
        matrix = matrix.loc[ranking.head(max_rows).index]
        st.info(f"Showing the {max_rows:,} loci with the strongest displayed value; downloads remain complete.")
    sort_options = ["Original order"] + list(matrix.columns)
    sort_choice = st.selectbox("Sort without row clustering", sort_options, key="t8_motif_occ_sort", help="When row clustering is off, keep input order or sort loci by one motif column.")
    annotations = row_groups if group_rows else None
    figure, ordered = make_motif_heatmap(
        matrix,
        title=f"{mode} across genomic regions",
        colorscale=[[0, "#F8FAFC"], [1, "#7C3AED"]] if mode == "Binary occurrence" else "Viridis",
        zmin=0,
        zmax=1 if mode != "Motif counts" else None,
        colorbar_title=mode,
        row_groups=annotations,
        cluster_rows=cluster_rows,
        cluster_columns=cluster_columns,
        sort_column=None if sort_choice == "Original order" else sort_choice,
    )
    render_adaptive_heatmap(figure, key="motif_group_heatmap")
    cols = st.columns(2)
    cols[0].download_button("Download displayed matrix", ordered.to_csv().encode(), "motif_occurrence_matrix.csv", "text/csv", key="t8_motif_occ_matrix_dl")
    cols[1].download_button("Download motif positions", result.positions.to_csv(sep="\t", index=False).encode(), "motif_positions.bed", "text/tab-separated-values", key="t8_motif_occ_bed_dl")
    figure_export_col, bundle_export_col = st.columns(2)
    render_plotly_figure_downloads(
        figure,
        file_stem="motif_occurrence_heatmap",
        key_prefix="t8_motif_occurrence_heatmap",
        width=1600,
        height=900,
        container=figure_export_col,
    )
    bundle_export_col.download_button(
        "Download complete motif scan bundle",
        _zip_tables(
            {
                "binary_occurrence.csv": result.binary,
                "motif_counts.csv": result.counts,
                "normalized_best_scores.csv": result.scores,
                "motif_positions.tsv": result.positions,
                "motif_thresholds.csv": result.thresholds,
            },
            result.settings,
        ),
        "PeakSig_motif_scan.zip",
        "application/zip",
        key="t8_motif_occ_bundle_dl",
    )
    with st.expander("Analysis settings and invalid regions"):
        st.json(result.settings)


def _comparison_spec(groups: pd.Series, prefix: str):
    available = sorted(groups.dropna().astype(str).unique())
    if len(available) < 2:
        raise MotifAnalysisError("At least two non-empty region groups are required.")
    mode = st.selectbox(
        "Comparison",
        ["One group vs all other analyzed groups", "One group vs selected group", "Every group vs all others", "One group vs external or matched background"],
        key=f"{prefix}_comparison",
        help="Define which locus groups are compared in the motif enrichment test.",
    )
    target = None
    comparisons = []
    if mode == "Every group vs all others":
        comparisons = [(f"{group} vs rest", [group], [other for other in available if other != group]) for group in available]
    else:
        target = st.selectbox("Target group", available, key=f"{prefix}_target", help="Locus group tested for motif enrichment or depletion.")
        if mode == "One group vs all other analyzed groups":
            comparisons = [(f"{target} vs rest", [target], [group for group in available if group != target])]
        elif mode == "One group vs selected group":
            controls = [group for group in available if group != target]
            control = st.selectbox("Control group", controls, key=f"{prefix}_control", help="Analyzed locus group used as the direct comparison for the target.")
            comparisons = [(f"{target} vs {control}", [target], [control])]
    return mode, target, comparisons


def _render_enrichment(
    region_ids: list[str],
    motif_ids: list[str],
    fasta_path: str,
    cluster_groups: pd.Series | None,
    *,
    prefix: str = "t8_motif_enrich",
    scan_state_key: str = "t8_motif_scan_result",
    allow_group_upload: bool = True,
    show_heading: bool = True,
) -> None:
    if show_heading:
        st.markdown("#### Motif enrichment across locus groups")
    st.caption("Group-based controls answer enrichment relative to the analyzed loci, not genome-wide enrichment.")
    uploaded_groups = None
    if allow_group_upload:
        uploaded_groups = st.file_uploader(
            "Optional locus grouping CSV/TSV",
            type=["csv", "tsv", "txt"],
            key=f"{prefix}_group_upload",
            help="Optional two-column table assigning each locus ID to a group.",
        )
    try:
        groups = _uploaded_groups(uploaded_groups, region_ids) if uploaded_groups is not None else cluster_groups
    except Exception as exc:
        st.error(str(exc))
        return
    if groups is None:
        st.info("Run unsupervised clustering first, or upload a two-column locus ID/group table.")
        return
    try:
        comparison_mode, target_group, comparisons = _comparison_spec(groups, prefix)
    except MotifAnalysisError as exc:
        st.warning(str(exc))
        return

    statistic = st.radio(
        "Test values",
        ["Binary occurrence (Fisher exact)", "Normalized scores (Mann–Whitney U)"],
        horizontal=True,
        key=f"{prefix}_stat",
        help="Test binary motif presence with Fisher's exact test or compare motif scores with Mann–Whitney U.",
    )
    alternative_label = st.selectbox(
        "Alternative hypothesis",
        ["Two-sided", "Enrichment / greater", "Depletion / less"],
        key=f"{prefix}_alt",
        help="Direction of the statistical alternative hypothesis.",
    )
    alternative = {"Two-sided": "two-sided", "Enrichment / greater": "greater", "Depletion / less": "less"}[alternative_label]
    external = comparison_mode == "One group vs external or matched background"
    background_regions = None
    quality = None
    external_source = None
    blacklist_upload = None
    if external:
        external_source = st.radio(
            "Background",
            ["Automatically generated GC/length matched regions", "User-supplied BED"],
            key=f"{prefix}_bg_source",
            help="Use matched genomic controls generated by PeakSig or provide your own background intervals.",
        )
        if external_source.startswith("Automatically"):
            cols = st.columns(2)
            ratio = int(cols[0].number_input("Controls per target", 2, 5, 3, 1, key=f"{prefix}_bg_ratio", help="Number of matched background regions generated for each target interval."))
            tolerance = float(cols[1].number_input("GC tolerance", 0.01, 0.20, 0.05, 0.01, key=f"{prefix}_bg_gc_tol", help="Maximum allowed GC-fraction difference between target and matched controls."))
            blacklist_upload = persistent_file_uploader(
                "Optional exclusion/blacklist BED",
                type=["bed", "narrowPeak", "broadPeak", "txt", "tsv"],
                key=f"{prefix}_blacklist_upload",
                help="Optional regions excluded while generating matched genomic controls.",
            )
        else:
            background_upload = persistent_file_uploader(
                "Background BED",
                type=["bed", "narrowPeak", "broadPeak", "txt", "tsv"],
                key=f"{prefix}_bg_upload",
                help="BED intervals used as the external motif-enrichment background.",
            )
    fpr, gc_matched, background_n, seed, ncpus = _render_scan_controls(f"{prefix}_scan")
    minimum_window = _render_minimum_window_control(prefix, region_ids)

    if st.button("Run motif enrichment", type="primary", key=f"{prefix}_run", disabled=len(motif_ids) < 1):
        try:
            scan_result = st.session_state.get(scan_state_key)
            active_groups = groups.copy()
            active_comparisons = comparisons
            if external:
                target_ids = list(groups[groups.astype(str) == str(target_group)].index)
                targets = ensure_minimum_region_width(regions_from_ids(target_ids), minimum_window)
                if external_source.startswith("Automatically"):
                    excluded_regions = regions_from_ids(region_ids)
                    if blacklist_upload is not None:
                        excluded_regions.extend(parse_bed_bytes(blacklist_upload.getvalue()))
                    background_regions, quality = generate_gc_length_matched_background(
                        targets,
                        fasta_path,
                        ratio=ratio,
                        gc_tolerance=tolerance,
                        random_seed=seed,
                        excluded=excluded_regions,
                    )
                else:
                    if background_upload is None:
                        raise MotifAnalysisError("Upload a background BED file before running enrichment.")
                    background_regions = parse_bed_bytes(background_upload.getvalue())
                if not background_regions:
                    raise MotifAnalysisError("No valid background intervals were available.")
                combined_regions = [*targets, *background_regions]
                combined_ids = tuple(region.region_id for region in combined_regions)
                background_bed = regions_to_bed(background_regions)
                with st.spinner("Scanning target and background regions with one calibrated threshold set…"):
                    scan_result = _cached_bed_scan(
                        regions_to_bed(combined_regions), tuple(motif_ids), fasta_path,
                        fpr, gc_matched, background_n, seed, ncpus, background_bed, minimum_window
                    )
                active_groups = pd.Series(
                    [str(target_group)] * len(target_ids) + ["External background"] * len(background_regions),
                    index=combined_ids,
                )
                active_comparisons = [(f"{target_group} vs external background", [str(target_group)], ["External background"])]
                st.session_state[f"{prefix}_background_bed"] = background_bed
                st.session_state[f"{prefix}_background_quality"] = quality
            elif (
                scan_result is None
                or list(scan_result.binary.columns) != list(motif_ids)
                or list(scan_result.binary.index) != region_ids
                or int(scan_result.settings.get("minimum_centered_window_bp", 0)) != minimum_window
            ):
                with st.spinner("Scanning the current loci before testing enrichment…"):
                    scan_result = _cached_region_scan(
                        tuple(region_ids), tuple(motif_ids), fasta_path, fpr, gc_matched,
                        background_n, seed, ncpus, minimum_window_bp=minimum_window,
                    )
                st.session_state[scan_state_key] = scan_result

            if statistic.startswith("Binary"):
                results = run_binary_motif_enrichment(scan_result.binary, active_groups, active_comparisons, alternative=alternative)
            else:
                results = run_score_motif_enrichment(scan_result.scores, active_groups, active_comparisons, alternative=alternative)
            if results.empty:
                raise MotifAnalysisError("No valid group comparisons remained after aligning loci and motif scores.")
            st.session_state[scan_state_key] = scan_result
            st.session_state[f"{prefix}_result"] = results
            st.session_state[f"{prefix}_fractions"] = motif_fraction_matrix(scan_result.binary, active_groups)
            st.session_state[f"{prefix}_continuous"] = not statistic.startswith("Binary")
            st.success(f"Completed {len(results):,} motif-comparison tests with BH correction.")
        except Exception as exc:
            st.error(f"Motif enrichment failed: {exc}")

    results = st.session_state.get(f"{prefix}_result")
    fractions = st.session_state.get(f"{prefix}_fractions")
    if results is None or fractions is None:
        return
    fraction_figure, ordered_fractions = make_motif_heatmap(
        fractions,
        title="Fraction of loci with a significant motif match",
        colorscale="Blues",
        zmin=0,
        zmax=1,
        colorbar_title="Positive fraction",
    )
    st.plotly_chart(apply_black_plot_text(fraction_figure), width="stretch")
    continuous = bool(st.session_state.get(f"{prefix}_continuous"))
    enrichment_figure = make_enrichment_bar(results, continuous=continuous)
    st.plotly_chart(apply_black_plot_text(enrichment_figure), width="stretch")
    st.dataframe(results, width="stretch", hide_index=True)
    cols = st.columns(2)
    cols[0].download_button("Download enrichment results", results.to_csv(index=False).encode(), "motif_enrichment.csv", "text/csv", key=f"{prefix}_results_dl")
    cols[1].download_button("Download group fractions", ordered_fractions.to_csv().encode(), "motif_group_fractions.csv", "text/csv", key=f"{prefix}_fraction_dl")
    fraction_export_col, enrichment_export_col = st.columns(2)
    render_plotly_figure_downloads(
        fraction_figure,
        file_stem="motif_group_fractions",
        key_prefix=f"{prefix}_fraction_figure",
        width=1600,
        height=900,
        container=fraction_export_col,
    )
    render_plotly_figure_downloads(
        enrichment_figure,
        file_stem="motif_enrichment",
        key_prefix=f"{prefix}_enrichment_figure",
        width=1600,
        height=900,
        container=enrichment_export_col,
    )
    background_bed = st.session_state.get(f"{prefix}_background_bed")
    if background_bed:
        st.download_button("Download generated/used background BED", background_bed, "motif_background.bed", "text/tab-separated-values", key=f"{prefix}_bg_dl")
        quality = st.session_state.get(f"{prefix}_background_quality")
        if quality is not None and not quality.empty:
            st.dataframe(quality.describe().T, width="stretch")


def _render_variants(motif_ids: list[str], fasta_path: str) -> None:
    st.markdown("#### Variant-dependent motif effects")
    st.caption("VCF positions are interpreted as 1-based. TSV positions are interpreted as 0-based. The first release supports SNVs only.")
    uploaded = st.file_uploader("Upload VCF or chromosome/position/REF/ALT TSV", type=["vcf", "tsv", "txt"], key="t8_motif_variant_upload", help="Upload SNVs as VCF or as a table containing chromosome, position, reference, and alternate alleles.")
    cols = st.columns(2)
    flank = int(cols[0].number_input("Sequence flank (bp)", 10, 250, 30, 5, key="t8_motif_var_flank", help="Reference sequence extracted on each side of the variant for motif scoring."))
    substantial_delta = float(cols[1].number_input("Substantial normalized score change", 0.01, 1.0, 0.10, 0.01, key="t8_motif_var_delta", help="Minimum ALT-minus-REF score change labeled as a substantial motif effect."))
    fpr, gc_matched, background_n, seed, ncpus = _render_scan_controls("t8_motif_var_scan")
    if st.button("Score REF and ALT alleles", type="primary", key="t8_motif_var_run", disabled=uploaded is None or len(motif_ids) < 1):
        try:
            with st.spinner("Validating variants and scoring motif matches over the altered nucleotide…"):
                result = _cached_variant_scan(
                    uploaded.getvalue(), uploaded.name, tuple(motif_ids), fasta_path, flank, fpr,
                    gc_matched, background_n, seed, ncpus, substantial_delta,
                )
            st.session_state["t8_motif_variant_result"] = result
            st.success(f"Scored {result.scores['variant_id'].nunique():,} variants against {len(motif_ids)} motifs.")
        except Exception as exc:
            st.error(f"Variant motif scoring failed: {exc}")
    result = st.session_state.get("t8_motif_variant_result")
    if result is None:
        return

    cols = st.columns([1.5, 1, 1])
    mode = cols[0].selectbox("Heatmap mode", ["Paired REF/ALT scores", "Delta scores", "Categorical effects"], key="t8_motif_var_mode", help="Display paired allele scores, their numeric difference, or categorical gain/loss effects.")
    row_order = cols[1].selectbox("Row ordering", ["Input order", "Cluster REF/ALT", "Cluster delta"], key="t8_motif_var_order", help="Keep input order or cluster variants by paired scores or allele-score changes.")
    max_rows = int(cols[2].number_input("Maximum variants shown", 50, 20000, min(5000, max(50, len(result.delta_matrix))), 50, key="t8_motif_var_max_rows", help="Maximum variants rendered in the heatmap; complete results remain downloadable."))
    row_ids = list(result.delta_matrix.index)
    if row_order == "Cluster REF/ALT":
        row_ids = clustered_order(result.paired_matrix)
    elif row_order == "Cluster delta":
        row_ids = clustered_order(result.delta_matrix)
    if len(row_ids) > max_rows:
        strongest = result.delta_matrix.abs().max(axis=1).sort_values(ascending=False).head(max_rows).index
        row_ids = [row for row in row_ids if row in set(strongest)]
        st.info(f"Showing {max_rows:,} variants with the largest absolute delta; downloads remain complete.")

    if mode == "Paired REF/ALT scores":
        displayed = result.paired_matrix.loc[row_ids]
        figure, ordered = make_motif_heatmap(
            displayed, title="Paired reference and alternate motif scores", colorscale="Viridis",
            zmin=0, zmax=1, colorbar_title="Normalized score",
        )
    elif mode == "Delta scores":
        displayed = result.delta_matrix.loc[row_ids]
        limit = float(st.slider("Displayed absolute delta range", 0.05, 1.0, 1.0, 0.05, key="t8_motif_var_delta_range", help="Symmetric color-scale limit for ALT-minus-REF motif score changes."))
        figure, ordered = make_motif_heatmap(
            displayed, title="ALT − REF normalized motif score", colorscale="RdBu_r",
            zmin=-limit, zmax=limit, zmid=0, colorbar_title="ALT − REF",
        )
    else:
        displayed = result.categorical_matrix.loc[row_ids]
        figure, ordered = make_variant_categorical_heatmap(displayed)
    render_adaptive_heatmap(figure, key="motif_variant_heatmap")
    cols = st.columns(2)
    cols[0].download_button("Download displayed matrix", ordered.to_csv().encode(), "variant_motif_matrix.csv", "text/csv", key="t8_motif_var_matrix_dl")
    cols[1].download_button("Download complete scores", result.scores.to_csv(index=False).encode(), "variant_motif_scores.csv", "text/csv", key="t8_motif_var_scores_dl")
    figure_export_col, bundle_export_col = st.columns(2)
    render_plotly_figure_downloads(
        figure,
        file_stem="variant_motif_heatmap",
        key_prefix="t8_variant_motif_heatmap",
        width=1600,
        height=900,
        container=figure_export_col,
    )
    bundle_export_col.download_button(
        "Download complete variant motif bundle",
        _zip_tables(
            {
                "complete_variant_scores.csv": result.scores,
                "paired_ref_alt_scores.csv": result.paired_matrix,
                "delta_scores.csv": result.delta_matrix,
                "categorical_effects.csv": result.categorical_matrix,
            },
            result.settings,
        ),
        "PeakSig_variant_motif_effects.zip",
        "application/zip",
        key="t8_motif_var_bundle_dl",
    )
    st.dataframe(result.scores, width="stretch", hide_index=True)
    if result.settings.get("invalid_variants"):
        st.warning(f"Skipped {len(result.settings['invalid_variants'])} invalid variants. See analysis settings for details.")
    with st.expander("Analysis settings and invalid variants"):
        st.json(result.settings)


def render_motif_analysis(region_ids: list[str], cluster_df: pd.DataFrame | None = None) -> None:
    """Render the integrated Motif Analysis workflow for the current locus matrix."""
    st.markdown("### 🧬 Motif Analysis")
    st.info(
        "Use the loci already loaded in the Epigenetic Context Explorer for motif occurrence and group enrichment, "
        "or upload variants for allele-specific motif scoring."
    )
    available, status = motif_backend_status()
    if not available:
        st.error(status)
        return
    st.caption(f"Backend: GimmeMotifs · Database: {MOTIF_DATABASE_NAME} {MOTIF_DATABASE_VERSION} · Assembly: hg38")

    catalog = load_motif_catalog()
    label_map = catalog.set_index("motif_id")["label"].to_dict()
    default_ids = []
    for factor in ("ASCL1", "NEUROD1"):
        matches = catalog[catalog["factor"].str.upper() == factor]
        if not matches.empty:
            default_ids.append(matches.iloc[0]["motif_id"])
    motif_ids = st.multiselect(
        "Transcription factor motifs (select 1–10)",
        options=list(catalog["motif_id"]),
        default=default_ids,
        format_func=lambda motif_id: label_map.get(motif_id, motif_id),
        max_selections=10,
        key="t8_motif_ids",
        help="TF name and stable JASPAR matrix ID are both shown so alternative PWMs remain distinguishable.",
    )
    fasta_default = resolve_hg38_fasta() or ""
    fasta_path = st.text_input(
        "Indexed hg38 reference FASTA",
        value=fasta_default,
        key="t8_motif_fasta_path",
        help="The FASTA must have a matching .fai index. Set PEAKSIG_HG38_FASTA for deployments.",
    ).strip()
    if len(motif_ids) < 1:
        st.warning("Select at least one motif to run an analysis.")
    if not fasta_path:
        st.error("Configure an indexed hg38 reference FASTA before scanning motifs.")
        return

    analysis = st.selectbox(
        "Motif analysis type",
        ["Occurrence matrix", "Group enrichment", "Variant effects"],
        key="t8_motif_analysis_type",
        help="Choose locus-level motif scanning, group-wise motif testing, or variant allele-effect analysis.",
    )
    groups = _cluster_series(cluster_df, region_ids)
    if analysis == "Occurrence matrix":
        _render_occurrence(region_ids, motif_ids, fasta_path, groups)
    elif analysis == "Group enrichment":
        _render_enrichment(region_ids, motif_ids, fasta_path, groups)
    else:
        _render_variants(motif_ids, fasta_path)


def render_grouped_motif_enrichment(
    region_ids: list[str],
    groups: pd.Series,
    *,
    key_prefix: str,
    title: str,
) -> None:
    """Render motif testing in the workflow that produced the locus groups."""
    with st.expander(title, expanded=False):
        st.caption(
            "Tests whether selected sequence motifs are preferentially enriched in the peak groups shown above. "
            "The same locus-level scan can be added to the focused co-localization landscape below."
        )
        available, status = motif_backend_status()
        if not available:
            st.error(status)
            return
        st.caption(
            f"Backend: GimmeMotifs · Database: {MOTIF_DATABASE_NAME} {MOTIF_DATABASE_VERSION} · Assembly: hg38"
        )

        catalog = load_motif_catalog()
        label_map = catalog.set_index("motif_id")["label"].to_dict()
        default_ids = []
        for factor in ("ASCL1", "NEUROD1"):
            matches = catalog[catalog["factor"].str.upper() == factor]
            if not matches.empty:
                default_ids.append(matches.iloc[0]["motif_id"])
        motif_ids = st.multiselect(
            "Transcription factor motifs (select 1–10)",
            options=list(catalog["motif_id"]),
            default=default_ids,
            format_func=lambda motif_id: label_map.get(motif_id, motif_id),
            max_selections=10,
            key=f"{key_prefix}_ids",
            help="One motif is sufficient. Select additional motifs for a jointly corrected comparison.",
        )
        fasta_path = st.text_input(
            "Indexed hg38 reference FASTA",
            value=resolve_hg38_fasta() or "",
            key=f"{key_prefix}_fasta_path",
            help="The FASTA must have a matching .fai index. Set PEAKSIG_HG38_FASTA for deployments.",
        ).strip()
        if not motif_ids:
            st.warning("Select at least one motif to run enrichment.")
        if not fasta_path:
            st.error("Configure an indexed hg38 reference FASTA before scanning motifs.")
            return
        _render_enrichment(
            region_ids,
            motif_ids,
            fasta_path,
            groups,
            prefix=key_prefix,
            scan_state_key=f"{key_prefix}_scan_result",
            allow_group_upload=False,
            show_heading=False,
        )


def _focused_scan_is_compatible(
    result,
    region_ids: list[str],
    motif_ids: list[str],
    *,
    minimum_window: int,
    fpr: float,
    gc_matched: bool,
    random_seed: int,
) -> bool:
    if result is None or not motif_ids:
        return False
    settings = result.settings
    return (
        list(result.binary.index) == region_ids
        and list(result.binary.columns) == list(motif_ids)
        and int(settings.get("minimum_centered_window_bp", 0)) == int(minimum_window)
        and np.isclose(float(settings.get("fpr", -1)), float(fpr))
        and bool(settings.get("gc_matched_threshold_background")) == bool(gc_matched)
        and int(settings.get("random_seed", -1)) == int(random_seed)
    )


def _select_focused_scan_result(
    direct_result,
    enrichment_result,
    region_ids: list[str],
    motif_ids: list[str],
    *,
    minimum_window: int,
    fpr: float,
    gc_matched: bool,
    random_seed: int,
):
    compatibility = dict(
        minimum_window=minimum_window,
        fpr=fpr,
        gc_matched=gc_matched,
        random_seed=random_seed,
    )
    if _focused_scan_is_compatible(direct_result, region_ids, motif_ids, **compatibility):
        return direct_result, "direct full-locus overlay scan"
    if _focused_scan_is_compatible(enrichment_result, region_ids, motif_ids, **compatibility):
        return enrichment_result, "compatible grouped-enrichment scan"
    return None, None


def render_focused_motif_overlay(
    region_ids: list[str],
    *,
    key_prefix: str,
) -> tuple[pd.DataFrame | None, str]:
    """Scan every displayed locus for an optional focused-landscape overlay.

    This path is deliberately independent of motif-enrichment comparisons. An
    enrichment run against an external background can therefore coexist with a
    complete locus-by-motif matrix used only for visualization.
    """
    with st.expander("🧬 Motif overlap overlay (no statistical test)", expanded=False):
        st.caption(
            "Scan every locus in the focused landscape directly. This does not run Fisher or Mann–Whitney tests "
            "and is independent of any target-versus-background motif enrichment analysis."
        )
        available, status = motif_backend_status()
        if not available:
            st.error(status)
            return None, "Binary occurrence"

        catalog = load_motif_catalog()
        label_map = catalog.set_index("motif_id")["label"].to_dict()
        valid_ids = set(catalog["motif_id"])
        grouped_selection = [
            motif_id for motif_id in st.session_state.get(f"{key_prefix}_ids", [])
            if motif_id in valid_ids
        ]
        if not grouped_selection:
            for factor in ("ASCL1", "NEUROD1"):
                matches = catalog[catalog["factor"].str.upper() == factor]
                if not matches.empty:
                    grouped_selection.append(matches.iloc[0]["motif_id"])
        overlay_ids_key = f"{key_prefix}_overlay_ids"
        if overlay_ids_key not in st.session_state:
            st.session_state[overlay_ids_key] = grouped_selection

        grouped_fasta = st.session_state.get(f"{key_prefix}_fasta_path") or resolve_hg38_fasta() or ""
        scan_defaults = {
            "fpr": st.session_state.get(f"{key_prefix}_scan_fpr", 0.01),
            "background_n": st.session_state.get(f"{key_prefix}_scan_background_n", 5000),
            "ncpus": st.session_state.get(f"{key_prefix}_scan_ncpus", 1),
            "gc_matched": st.session_state.get(f"{key_prefix}_scan_gc", True),
            "random_seed": st.session_state.get(f"{key_prefix}_scan_seed", 42),
        }
        # Motif searches and scanner settings are also buffered so typing/selecting
        # cannot trigger an expensive full-page rerun before the scan is requested.
        with st.form(f"{key_prefix}_overlay_form", clear_on_submit=False):
            motif_ids = st.multiselect(
                "Motifs to add to the focused heatmap (select 1–10)",
                options=list(catalog["motif_id"]),
                format_func=lambda motif_id: label_map.get(motif_id, motif_id),
                max_selections=10,
                key=overlay_ids_key,
                help="Choose one to ten motifs to scan and add as an aligned third heatmap.",
            )
            fasta_path = st.text_input(
                "Indexed hg38 reference FASTA",
                value=grouped_fasta,
                key=f"{key_prefix}_overlay_fasta_path",
                help="Path to the hg38 reference FASTA; a matching .fai index is required.",
            ).strip()
            fpr, gc_matched, background_n, seed, ncpus = _render_scan_controls(
                f"{key_prefix}_overlay_scan", defaults=scan_defaults
            )
            minimum_window = _render_minimum_window_control(
                f"{key_prefix}_overlay",
                region_ids,
                default_value=int(st.session_state.get(f"{key_prefix}_minimum_window", 100)),
            )
            scan_clicked = st.form_submit_button(
                "Scan all displayed loci for motif overlay",
                type="primary",
            )

        if scan_clicked and (not motif_ids or not fasta_path):
            st.warning("Select at least one motif and provide the indexed hg38 FASTA before scanning.")
        elif scan_clicked:
            try:
                with st.spinner(
                    f"Scanning all {len(region_ids):,} displayed loci with {len(motif_ids)} motif(s)…"
                ):
                    overlay_result = _cached_region_scan(
                        tuple(region_ids), tuple(motif_ids), fasta_path, fpr, gc_matched,
                        background_n, seed, ncpus, minimum_window_bp=minimum_window,
                    )
                st.session_state[f"{key_prefix}_overlay_scan_result"] = overlay_result
                st.success(
                    f"Motif overlay is ready for {len(overlay_result.binary):,} loci and "
                    f"{len(overlay_result.binary.columns):,} motif(s)."
                )
            except Exception as exc:
                st.error(f"Motif overlay scan failed: {exc}")

        direct_result = st.session_state.get(f"{key_prefix}_overlay_scan_result")
        enrichment_result = st.session_state.get(f"{key_prefix}_scan_result")
        result, source = _select_focused_scan_result(
            direct_result,
            enrichment_result,
            region_ids,
            motif_ids,
            minimum_window=minimum_window,
            fpr=fpr,
            gc_matched=gc_matched,
            random_seed=seed,
        )

        if result is None:
            if enrichment_result is not None:
                st.info(
                    "The existing enrichment scan covers a different locus universe or settings. "
                    "Use the button above to scan every displayed locus without rerunning statistical tests."
                )
            else:
                st.info("Run the scan above to add motif overlaps to the focused landscape.")
            return None, "Binary occurrence"

        st.caption(f"Using the {source}.")
        include_motifs = st.checkbox(
            "Add motif results as a third heatmap",
            value=True,
            key=f"{key_prefix}_focused_include",
            help="Append the stored motif scan as an aligned heatmap beside the accessibility and factor landscapes.",
        )
        if not include_motifs:
            return None, "Binary occurrence"
        display_mode = st.selectbox(
            "Motif heatmap values",
            ["Binary occurrence", "Motif counts", "Normalized best score"],
            key=f"{key_prefix}_focused_mode",
            help="Choose whether the motif overlay shows presence, hit counts, or normalized best scores.",
        )
        matrix = {
            "Binary occurrence": result.binary,
            "Motif counts": result.counts,
            "Normalized best score": result.scores,
        }[display_mode].reindex(index=region_ids, columns=motif_ids)
        matrix = matrix.rename(
            columns={motif_id: label_map.get(motif_id, motif_id) for motif_id in motif_ids}
        )
        return matrix, display_mode
