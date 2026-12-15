"""User-facing PeakSig manual, tutorials, and result interpretation guide."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import database_id, db_config
from peaksig.ui_shell import (
    WORKFLOW_RESTORED_ROUTE_KEY,
    WORKFLOW_ROUTE_KEY,
    WORKFLOW_UPLOAD_STORE_KEY,
)


APP_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_BED = APP_ROOT / "assets" / "examples" / "prostate_risk_loci_hg38.bed"
EXAMPLE_GENES = b"ASCL1\nMYC\nNKX2-1\nPOU2F3\nSOX2\nTP53\n"
MANUAL_SCREENSHOT_DIR = APP_ROOT / "assets" / "manual"
VISUALIZATION_SCREENSHOT_DIR = MANUAL_SCREENSHOT_DIR / "visualizations"
ENCODE_METADATA_DIR = APP_ROOT / "databases" / "metadata_files_ENCODE"
CISTROME_METADATA_FILE = APP_ROOT / "databases" / "cistrome_all_modalities_mapping_final.csv"


REFERENCE_COLLECTION_DETAILS = {
    "ENCODE Histone": {
        "accessed": "5 June 2026",
        "version": "Not specified",
        "analysis": "ENCODE histone-modification tracks were indexed for enrichment analysis.",
        "notes": "The downloadable ENCODE histone metadata table lists the included samples and track annotations.",
        "pubmed_id": "41168159",
        "citation": 'Kagda et al. "Data navigation on the ENCODE portal." Nature Communications (2025).',
    },
    "ENCODE TFs": {
        "accessed": "5 June 2026",
        "version": "Not specified",
        "analysis": "ENCODE transcription-factor binding tracks were indexed for enrichment analysis.",
        "notes": "The downloadable ENCODE TF metadata table lists the included samples and track annotations.",
        "pubmed_id": "41168159",
        "citation": 'Kagda et al. "Data navigation on the ENCODE portal." Nature Communications (2025).',
    },
    "ENCODE ATAC (ENCODE only)": {
        "accessed": "5 June 2026",
        "version": "Not specified",
        "analysis": "Only ATAC-seq files from the ENCODE project were included.",
        "notes": "The downloadable ENCODE ATAC metadata table lists the included samples and track annotations.",
        "pubmed_id": "41168159",
        "citation": 'Kagda et al. "Data navigation on the ENCODE portal." Nature Communications (2025).',
    },
    "CATlas Human Enhancer": {
        "accessed": "Not specified",
        "version": "Not specified",
        "analysis": (
            "Multiome fragment files were processed with ArchR. Arrow files were generated with "
            "a minimum TSS enrichment of 4 and at least 1,000 fragments per cell, followed by "
            "doublet identification and removal. Cell barcodes were assigned to the published "
            "cell-type annotations. Cells were then aggregated into annotation-level pseudobulk "
            "profiles, and ArchR reproducible peak calling produced one peak set per annotated group."
        ),
        "notes": "",
        "pubmed_id": "34774128",
        "citation": 'Zhang et al. "A single-cell atlas of chromatin accessibility in the human genome." Cell (2021).',
    },
    "TCGA ATAC": {
        "accessed": "Not specified",
        "version": "Replicate consensus v2 (501 bp flanks)",
        "analysis": (
            "Within each technical replicate, we ranked the normalized signal across 501 bp "
            "pan-cancer peak windows and fitted a knee using the maximum distance below the chord "
            "joining the rank curve endpoints. We retained windows with signal above both technical "
            "replicate knees, extended each window by 501 bp on either side within chromosome "
            "bounds, and merged overlapping or adjacent windows."
        ),
        "notes": "The collection contains 386 paired tumor aliquots across 23 cancer types.",
        "pubmed_id": "30361341",
        "citation": 'Corces et al. "The chromatin accessibility landscape of primary human cancers." Science (2018).',
    },
    "NCI-60 (cell line)": {
        "accessed": "Not specified",
        "version": "Not specified",
        "analysis": (
            "FASTQ files were downloaded from GEO and aligned to hg38 with BWA-MEM. Alignments "
            "were coordinate-sorted with SAMtools, and PCR duplicates were marked with Picard. "
            "Broad peaks were called separately for each replicate with MACS3 using --broad. For "
            "samples with multiple replicates, only regions supported by both replicates were "
            "retained; when only one experiment was available, its called peak set was used directly."
        ),
        "notes": "",
        "pubmed_id": "33658503",
        "citation": (
            'Gopi and Kidder. "Integrative pan cancer analysis reveals epigenomic variation in '
            'cancer type and cell specific chromatin domains." Nature Communications (2021).'
        ),
    },
    "SCLC (cell line)": {
        "accessed": "Not specified",
        "version": "Not specified",
        "analysis": (
            "FASTQ files were downloaded from GEO and aligned to hg38 with BWA-MEM. Alignments "
            "were coordinate-sorted with SAMtools, and PCR duplicates were marked with Picard. "
            "Broad peaks were called separately for each replicate with MACS3 using --broad. For "
            "samples with multiple replicates, only regions supported by both replicates were "
            "retained; when only one experiment was available, its called peak set was used directly."
        ),
        "notes": "",
        "pubmed_id": "29945888",
        "citation": (
            'Huang et al. "POU2F3 is a master regulator of a tuft cell-like variant of small cell '
            'lung cancer." Genes & Development (2018).'
        ),
    },
    "Cistrome Tranfac": {
        "accessed": "17 February 2026",
        "version": "Version 3.0",
        "analysis": "Curated transcription-factor binding experiments from Cistrome Data Browser were indexed.",
        "notes": "",
        "pubmed_id": "30462313",
        "citation": (
            'Zheng et al. "Cistrome Data Browser: expanded datasets and new tools for gene '
            'regulatory analysis." Nucleic Acids Research (2019).'
        ),
    },
    "Cistrome Chromatin Accessibility": {
        "accessed": "17 February 2026",
        "version": "Version 3.0",
        "analysis": "Curated chromatin-accessibility experiments from Cistrome Data Browser were indexed.",
        "notes": "",
        "pubmed_id": "30462313",
        "citation": (
            'Zheng et al. "Cistrome Data Browser: expanded datasets and new tools for gene '
            'regulatory analysis." Nucleic Acids Research (2019).'
        ),
    },
    "Cistrome Histone": {
        "accessed": "17 February 2026",
        "version": "Version 3.0",
        "analysis": "Curated histone-modification experiments from Cistrome Data Browser were indexed.",
        "notes": "",
        "pubmed_id": "30462313",
        "citation": (
            'Zheng et al. "Cistrome Data Browser: expanded datasets and new tools for gene '
            'regulatory analysis." Nucleic Acids Research (2019).'
        ),
    },
    "Fetal Lung": {
        "accessed": "Not specified",
        "version": "Not specified",
        "analysis": (
            "Multiome fragment files were processed with ArchR. Arrow files were generated with "
            "a minimum TSS enrichment of 4 and at least 1,000 fragments per cell, followed by "
            "doublet identification and removal. Cell barcodes were assigned to the published "
            "cell-type annotations. Cells were then aggregated into annotation-level pseudobulk "
            "profiles, and ArchR reproducible peak calling produced one peak set per annotated group."
        ),
        "notes": "",
        "pubmed_id": "36493756",
        "citation": (
            'He et al. "A human fetal lung cell atlas uncovers proximal-distal gradients of '
            'differentiation and key regulators of epithelial fates." Cell (2022).'
        ),
    },
}

REFERENCE_DETAIL_KEYS_BY_ID = {
    "catlas_human_enhancer": "CATlas Human Enhancer",
    "cistrome_chromatin_accessibility": "Cistrome Chromatin Accessibility",
    "cistrome_histone": "Cistrome Histone",
    "cistrome_tranfac": "Cistrome Tranfac",
    "encode_atac_encode_only": "ENCODE ATAC (ENCODE only)",
    "encode_histone": "ENCODE Histone",
    "encode_tfs": "ENCODE TFs",
    "fetal_lung": "Fetal Lung",
    "nci_60_cell_line": "NCI-60 (cell line)",
    "sclc_cell_line": "SCLC (cell line)",
    "tcga_atac": "TCGA ATAC",
}


def _reference_collection_detail(database_name: str) -> dict:
    """Resolve static citation details through a registry ID, not a mutable label."""
    detail_key = REFERENCE_DETAIL_KEYS_BY_ID.get(database_id(database_name), database_name)
    return REFERENCE_COLLECTION_DETAILS.get(detail_key, {})


ENCODE_METADATA_DOWNLOADS = (
    ("ENCODE histone metadata", "ENCODE_histone_metadata.tsv"),
    ("ENCODE TF metadata", "ENCODE_TF_metadata.tsv"),
    ("ENCODE ATAC metadata", "ENCODE_atacEncode_metadata.tsv"),
)


MANUAL_SECTIONS = (
    "Input formats",
    "Reference Enrichment",
    "Gene-Centric Enrichment",
    "Locus Explorer",
    "Pattern Enrichment",
    "[Pseudo]bulk Profiling",
    "Interpreting results",
    "Reference collections",
    "Reproducibility & limitations",
    "Troubleshooting & support",
)


VISUALIZATION_EXPLANATIONS = (
    (
        "Dynamic Multi-Level Enrichment Profile",
        """
This boxplot shows how strongly the query regions overlap reference epigenomic tracks and how the scores vary across datasets.

- **X-axis (GIGGLE score or log2 odds ratio):** Higher values indicate stronger enrichment of the query regions in the reference tracks.
- **Y-axis (enrichment profile):** Factors, histone marks, organs, tissues, or other selected biological groups, ranked by their median score.
- **Box and center line:** The box spans the interquartile range (25th-75th percentiles), and the line marks the median.
- **Points:** Individual reference tracks, jittered to show sample density and unusually high or low values.
        """,
    ),
    (
        "Factor Co-Localization Matrix",
        """
This heatmap tests whether selected enriched factors occur at the same query loci or occupy different subsets of the input regions.

- **Columns:** Selected transcription factors or histone marks.
- **Rows:** Individual query loci, ordered so loci with similar occupancy profiles are adjacent.
- **Cell color (track overlap %):** Percentage of reference tracks for a factor that overlap the locus, from 0% (white) to 100% (dark blue).
- **Left annotation:** Co-localization clusters assigned to loci with similar factor-overlap patterns.
        """,
    ),
    (
        "Factor Overlap Across Clusters",
        """
This grouped horizontal bar chart compares the frequency of factor overlap across co-localization clusters or regulatory prototypes.

- **X-axis (loci with factor overlap %):** Percentage of loci in a cluster that overlap the factor.
- **Y-axis:** Candidate transcription factors or chromatin marks.
- **Bar colors:** Peak clusters, using the same cluster colors as the associated heatmap.
        """,
    ),
    (
        "Prototype Assignment and Binary Landscape Heatmap",
        """
This binary heatmap summarizes chromatin-accessibility patterns across samples and groups consensus peaks into regulatory prototypes.

- **Columns:** Individual samples, with a top annotation showing their cohort or group.
- **Top mini heatmap:** For up to 12 prototypes, the fraction of member peaks present in each sample. Additional annotation strips can be selected from uploaded sample metadata.
- **Rows:** Consensus peaks that pass the active-sample filters.
- **Cells:** Binary overlap state, where 1 indicates an accessible or overlapping peak and 0 indicates no overlap.
- **Left annotation (P1, P2, ...):** Regulatory prototypes assigned to peaks with similar binary patterns.
        """,
    ),
    (
        "Dual Co-Localization Landscape and Focused Factor Profile",
        """
This aligned two-panel view compares the input accessibility landscape with reference factor binding across the same ordered loci.

- **Left heatmap:** Samples are columns and consensus peaks are rows; the top strip marks sample groups.
- **Right heatmap:** Selected factors are columns and the rows match the exact loci and order of the left heatmap.
- **Factor-overlap cells:** The color intensity represents the percentage of reference tracks for a factor that overlap each locus.
- **Left annotations:** The same prototype or cluster assignments are retained across both panels.
        """,
    ),
    (
        "Factor Overlap Across Row Groups",
        """
This grouped horizontal bar chart summarizes reference-factor occupancy across the regulatory prototypes or clusters identified in the landscape heatmap.

- **X-axis (loci with factor overlap %):** Percentage of loci in each row group that overlap the factor.
- **Y-axis:** Selected transcription factors or histone marks.
- **Bar colors:** Row groups or prototypes, matched to the heatmap annotations.
        """,
    ),
    (
        "Continuous Regulatory Landscape Heatmap",
        """
This heatmap displays quantitative accessibility or signal values across samples and groups peaks with similar continuous profiles.

- **Columns:** Bulk or pseudobulk samples, with a top annotation indicating cohort, phenotype, or another selected sample group.
- **Rows:** Filtered peaks ordered by their cluster assignment.
- **Cell color:** Relative continuous signal intensity for each peak-sample pair.
- **Left annotation (C1, C2, ...):** Regulatory clusters discovered by the selected clustering method.
        """,
    ),
    (
        "Supervised Binary Landscape Heatmap",
        """
This supervised heatmap shows how loci overlap reference epigenomic tracks and arranges rows by their statistical relationship to a selected target group.

- **Columns:** Reference tracks, ordered with target tracks on the left and background tracks on the right.
- **Top annotations:** The first bar marks target versus background, and the second marks the selected biological annotation.
- **Rows:** Loci partitioned into **Target**, **BG**, and **NS** classes according to the supervised comparison.
- **Target:** Significantly higher overlap in the target cohort; **BG:** significantly higher overlap in the background cohort; **NS:** no significant difference after multiple-testing correction.
- **Cells:** Binary overlap state for each locus-track pair.
        """,
    ),
    (
        "Accessibility Signal Distribution by Category",
        """
This stratified horizontal boxplot compares reference-track overlap percentages across biological categories for a selected statistical class of loci.

- **X-axis (overlap %):** Percentage of tracks within a category that overlap the evaluated loci.
- **Y-axis:** Categories from the selected grouping annotation, such as organ or tissue system, ranked by median overlap.
- **Boxes and points:** Distribution across loci within each category, with optional individual-locus points.
        """,
    ),
    (
        "Pan-Cancer RNA-seq Expression Plot",
        """
This TCGA plot compares sample-level gene expression between primary tumors and matched normal tissues across selected cancer cohorts.

- **X-axis:** TCGA cohort abbreviations; users can include all cohorts or select a subset.
- **Y-axis:** Gene expression shown as log2(CPM + 1).
- **Points:** Individual tumor and normal biospecimens, jittered to display density and expression ranges.
- **Boxplots:** Semi-transparent summaries of the tumor and normal distributions.
- **Significance marks:** Stars above a cohort indicate the tumor-versus-normal Mann-Whitney test result: `*` P <= 0.05, `**` P <= 0.01, `***` P <= 0.001, and `****` P <= 0.0001.
        """,
    ),
)


TABLE_EXPLANATIONS = (
    (
        "Query, module, and track identification",
        """
- **`Input_BED` / `input_group`:** Uploaded BED filename in Reference Enrichment, or a user-defined feature group such as *Target genes* in Gene-Centric Enrichment.
- **`Cluster_ID` / `Cluster`:** Numeric identifier and readable label for a co-accessibility module discovered in Pattern Enrichment or [Pseudo]bulk Profiling.
- **Statistical Group:** Specificity class assigned in Epigenetic Context Explorer, such as Target-Specific, Background-Specific, Shared, or Not Significant.
- **`Reference_Database` / `db_origin`:** Reference atlas or assay collection queried by PeakSig.
- **`track_id`:** Internal numeric index that maps the reference track within the `.bedxp2` database.
- **`track_name`:** Original accession or filename of the reference experiment.
- **`display_name` / `Display_Label`:** Cleaned, human-readable track or factor label used in plots and tooltips.
- **`Factor`:** Profiled transcription factor, histone modification, or chromatin-accessibility assay.
        """,
    ),
    (
        "Overlap counts, universe sizes, and ratios",
        """
- **`track_bins_total`:** Number of indexed 500-bp genomic bins occupied by the reference track.
- **`track_peaks_total`:** Number of discrete peak intervals in the reference track.
- **`Observed Hits` / `exact_overlap_query_peaks` / `exact_overlaps`:** Unique query intervals that overlap at least one peak in the reference track.
- **`query_peaks` / `query_peaks_total`:** Valid query intervals or tested features evaluated in the run.
- **`global_overlaps`:** Overlapping intervals observed across the global comparison set or combined universe.
- **`total_overlaps`:** Pairwise query-reference intersection events; one query interval can contribute more than one event.
- **`Overlap_Ratio`:** Fraction of a cluster's query peaks that overlap the reference track: `exact_overlap_query_peaks / cluster_peaks_total`.

**Gene-Centric Enrichment contingency fields**

- **`a_hit` / `a_total`:** Target-set genes overlapping the reference track and the total number of submitted target genes.
- **`b_hit` / `b_total`:** Background genes or regions overlapping the track and the total background universe.
- **`Density_A (%)`:** Percentage of target-set genes overlapping the track: `(a_hit / a_total) x 100`.
- **`Density_B (%)`:** Percentage of background features overlapping the track: `(b_hit / b_total) x 100`.
        """,
    ),
    (
        "Enrichment effect size and statistical significance",
        """
- **`giggle_score`:** PeakSig's composite ranking metric combining excess-overlap significance with relative enrichment magnitude. Higher values indicate stronger overlap enrichment.
- **`odds_ratio` / `OR`:** Odds of track overlap in the query or target set relative to the genomic or background expectation. Values above 1 indicate enrichment; values below 1 indicate depletion.
- **`Log2OR`:** Base-2 logarithm of the odds ratio. Zero indicates no enrichment, positive values indicate enrichment, and negative values indicate depletion.
- **`fisher_pvalue` / `Pval`:** Raw p-value from Fisher's exact or contingency testing. A displayed value of 0 can represent significance below floating-point precision.
- **`FDR_qval`:** Benjamini-Hochberg false-discovery-rate-adjusted p-value across evaluated tracks. `FDR_qval < 0.05` is commonly treated as significant.
- **`MinusLog10Pval`:** Negative base-10 logarithm of the raw p-value; larger values indicate stronger statistical significance.
        """,
    ),
    (
        "Biological, anatomical, and sample metadata",
        """
- **`level_1_system`:** Broad physiological or anatomical system.
- **`level_2_system`:** Intermediate organ or subsystem within `level_1_system`.
- **`level_3_system`:** Fine-grained tissue, lineage, or histological subtype.
- **`Ontology`:** Standardized cell line, primary cell type, or biosample term.
- **`Organ`:** Specific anatomical organ or tissue source recorded by the source database.
- **`broad_organ`:** High-level organ-system grouping used for cross-database plotting.
- **`classification`:** Biosample category, such as cell line, primary cell, tissue, or in-vitro differentiated cells.
- **`organ_slims` / `cell_slims`:** Standardized ontology-slim terms summarizing broad organ and cell-type hierarchies.
- **`cancer`:** Cancer versus non-cancer disease-state annotation.
- **`Sample_info`:** Additional donor, treatment, or quality-control metadata when available.
- **`genome`:** Reference genome assembly, such as hg38.

Available metadata fields depend on the selected reference collection; unavailable annotations are left blank or marked as unannotated.
        """,
    ),
)


def _manual_screenshot(number: int) -> None:
    """Render a screenshot embedded in the original PeakSig tutorial document."""
    screenshot = MANUAL_SCREENSHOT_DIR / f"image{number}.png"
    if screenshot.exists():
        image_column, _ = st.columns(2, gap="small")
        with image_column:
            st.image(str(screenshot), width="stretch")
    else:
        st.warning(f"Tutorial screenshot {number} is unavailable in this installation.")


def _visualization_screenshot(number: int) -> None:
    """Render a plot screenshot embedded in the visualization guide document."""
    screenshot = VISUALIZATION_SCREENSHOT_DIR / f"plot_type_{number:02d}.png"
    if screenshot.exists():
        image_column, _ = st.columns(2, gap="small")
        with image_column:
            st.image(str(screenshot), width="stretch")
    else:
        st.warning(f"Visualization screenshot {number} is unavailable in this installation.")


def _render_visualization_explanations() -> None:
    """Explain each major PeakSig plot in a separate, illustrated expander."""
    for number, (label, explanation) in enumerate(VISUALIZATION_EXPLANATIONS, start=1):
        with st.expander(label):
            _visualization_screenshot(number)
            st.markdown(explanation)


def _render_table_explanations() -> None:
    """Explain the shared enrichment and annotation-table fields."""
    st.caption(
        "PeakSig uses a shared core table structure across workflows. "
        "Some workflow- or database-specific columns appear only when applicable."
    )
    for label, explanation in TABLE_EXPLANATIONS:
        with st.expander(label):
            st.markdown(explanation)


def _example_bed_bytes() -> bytes:
    return EXAMPLE_BED.read_bytes()


@st.cache_data(show_spinner=False)
def _download_file_bytes(path: str, size: int, modified_ns: int) -> bytes:
    """Cache a downloadable file while invalidating when its on-disk version changes."""
    del size, modified_ns
    return Path(path).read_bytes()


def _load_example(route_key: str, upload_key: str) -> None:
    """Place the bundled BED in a persistent uploader and open its workflow."""
    upload_store = st.session_state.setdefault(WORKFLOW_UPLOAD_STORE_KEY, {})
    upload_store[upload_key] = [
        {
            "name": EXAMPLE_BED.name,
            "type": "text/plain",
            "data": _example_bed_bytes(),
        }
    ]
    st.session_state[WORKFLOW_ROUTE_KEY] = route_key
    st.session_state.pop(WORKFLOW_RESTORED_ROUTE_KEY, None)


def _render_quick_start() -> None:
    st.subheader("Quick start")
    st.write(
        "PeakSig is a downstream genomic-region enrichment and annotation tool. "
        "Provide biologically validated human genomic regions, choose a reference "
        "collection, and use the returned statistics and metadata to identify "
        "matching regulatory contexts."
    )
    st.info(
        "All enrichment reference collections are indexed on human hg38. Convert "
        "regions from another assembly with Genome Build Conversion before analysis.",
        icon="🧬",
    )

    st.markdown("#### Interactive example: prostate risk loci")
    st.write(
        "The bundled example contains 613 hg38 intervals. Load it directly into a "
        "workflow or download it to inspect the accepted BED format."
    )
    example_bytes = _example_bed_bytes()
    download_col, enrichment_col, matrix_col = st.columns([1, 1.15, 1.25])
    download_col.download_button(
        "Download example BED",
        data=example_bytes,
        file_name=EXAMPLE_BED.name,
        mime="text/plain",
        width="stretch",
    )
    enrichment_col.button(
        "Load in Reference Enrichment",
        type="primary",
        width="stretch",
        on_click=_load_example,
        args=("region_enrichment", "s_up_0"),
    )
    matrix_col.button(
        "Load in Context Explorer",
        width="stretch",
        on_click=_load_example,
        args=("gwas", "t8_bed_file"),
    )

    with st.expander("Reference Enrichment tutorial", expanded=True):
        st.markdown(
            """
1. Select **Load in Reference Enrichment** above.
2. Choose a biological context and reference database. **ENCODE Histone** is a useful first overview.
3. Click **Run Analysis**, then keep **GIGGLE Score** in the plotting-metric dropdown inside **Plot settings**.
4. Inspect the factor and grouping controls above the plot. Increase **Top Factors/Groups** to broaden the display.
5. Treat high positive scores as candidates, then inspect odds ratios, overlap counts, FDR values, metadata, and biological replication in the table.
6. Download the complete result table; it is not restricted to the rows currently shown in the plot.
            """
        )
        st.warning(
            "A high-ranked reference is an overlap association, not proof of direct "
            "regulation, causality, or experimental quality.",
            icon="⚠️",
        )

    with st.expander("Epigenetic Context Explorer tutorial"):
        st.markdown(
            """
1. Select **Load in Context Explorer** above and click **Ingest & Build Matrix**.
2. The binary matrix records whether each locus overlaps each reference track.
3. Start with **Unsupervised clustering & landscape** to discover locus subsets without labels.
4. Use **Supervised two-group specificity** only when meaningful locus groups or statistical classes are available.
5. Heatmap row/column limits change rendering only; full results remain available for download.
6. Use the focused landscape to validate selected factors and optionally add direct motif-presence overlays.
            """
        )

    st.markdown("#### Gene-list example")
    st.download_button(
        "Download example gene list",
        data=EXAMPLE_GENES,
        file_name="peaksig_example_genes.txt",
        mime="text/plain",
    )


def _render_reference_tutorial() -> None:
    st.subheader("Reference Enrichment")
    st.write(
        "This example uses enhancers preferentially active in the ASCL1-positive "
        "subtype of small cell lung cancer (SCLC) to demonstrate organ-level "
        "H3K27ac enrichment and transcription-factor enrichment."
    )

    st.markdown("#### ENCODE histone enrichment")
    st.write(
        "Upload a BED file, select **ENCODE Histone** as the reference database, "
        "and click **Run Analysis**."
    )
    _manual_screenshot(1)
    st.write(
        "PeakSig initially summarizes enrichment across the available histone "
        "marks. This overview can reveal which chromatin features are most "
        "strongly represented in the query set."
    )
    _manual_screenshot(2)
    st.write(
        "To focus on active enhancers, select **H3K27ac** as the Target Factor "
        "and **broad_organ** as the Grouping Annotation."
    )
    _manual_screenshot(3)
    st.write(
        "PeakSig then retains H3K27ac tracks and summarizes enrichment across "
        "broad organ categories."
    )
    _manual_screenshot(4)
    st.write(
        "ENCODE metadata include sample classification and cancer status. Open "
        "**Plot settings** and choose **Cancer status** under **Split boxes by** "
        "to compare cancer and non-cancer reference tracks."
    )
    _manual_screenshot(5)

    st.markdown("#### Cistrome transcription-factor enrichment")
    st.write(
        "Upload the BED file, select **Cistrome Tranfac**, and run the analysis."
    )
    _manual_screenshot(6)
    st.write(
        "In this example, ASCL1 is the highest-ranked transcription factor, "
        "consistent with the biological identity of the query enhancers."
    )
    _manual_screenshot(7)
    st.write(
        "For focused co-localization, choose the uploaded BED file and the "
        "factors to display. PeakSig proposes the five highest-ranked factors by "
        "default; the clustering method and number of clusters can be changed."
    )
    _manual_screenshot(8)
    st.write(
        "The heatmap shows the percentage of reference tracks for each factor "
        "that overlap each query locus. The bar chart reports, for every cluster, "
        "the percentage of loci overlapped by each selected factor."
    )
    _manual_screenshot(9)


def _render_gene_tutorial() -> None:
    st.subheader("Gene-Centric Enrichment")
    st.write(
        "Gene-centric analysis converts a target gene list into promoter or "
        "gene-body intervals and compares their reference-track enrichment with "
        "a background gene set. This example examines neuroendocrine genes used "
        "to classify SCLC."
    )
    st.write(
        "Paste or upload the target gene list. Use the **Background genes (optional)** "
        "panel next to it to paste or upload a comparison list; leave it blank to use "
        "all other GENCODE genes, as this example does. Target genes are excluded from "
        "the background. Open **BED Generation** to choose promoter or gene-body regions "
        "and set the same flanks for both lists. Select a reference database and click "
        "**Run Analysis**; PeakSig generates the intervals and performs "
        "enrichment in one step."
    )
    _manual_screenshot(10)
    st.write(
        "For histone or chromatin-accessibility collections, select a target "
        "factor and group the results by an organ annotation. In this example, "
        "the neuroendocrine gene set shows its strongest promoter-associated "
        "H3K27ac enrichment in Brain/CNS reference groups."
    )
    _manual_screenshot(11)


def _render_locus_tutorial() -> None:
    st.subheader("Locus Explorer")
    st.write(
        "The Locus Explorer summarizes reference-track support around one genomic "
        "coordinate or gene-centered window. Enter a coordinate, select a "
        "reference database, and click **Search Locus**."
    )
    _manual_screenshot(12)
    st.write(
        "For histone collections, select a target modification and a grouping "
        "annotation. The bar chart reports the percentage of tracks in each group "
        "that overlap the locus."
    )
    _manual_screenshot(13)


def _render_pattern_tutorial() -> None:
    st.subheader("Pattern Enrichment")
    st.write(
        "Pattern Enrichment analyzes multiple BED files together. PeakSig merges "
        "overlapping intervals into a consensus set, constructs a binary "
        "peak-by-sample matrix, and clusters loci with similar presence/absence "
        "patterns."
    )
    st.warning(
        "Provide quality-controlled BED, narrowPeak, or broadPeak files generated "
        "upstream. PeakSig does not perform read preprocessing, peak calling, or "
        "differential-accessibility testing.",
        icon="⚠️",
    )
    st.write(
        "Both examples load hg38 ATAC-seq replicate-consensus peaks for five LUAD "
        "and five LUSC samples, using 501 bp flanks on each retained window before merging. "
        "The bundled sample metadata CSV sets the cohort "
        "and display label for each sample. **Download example** includes the BEDs "
        "and the CSV. For your own files, upload sample metadata or infer groups "
        "from filename prefixes, then click **Ingest & Build Matrix**."
    )
    _manual_screenshot(14)
    st.write(
        "Choose K-means or DynamicTreeCut. The minimum and maximum active-sample "
        "filters determine which consensus loci are retained: the minimum removes "
        "sparsely supported loci, while the maximum can exclude ubiquitous loci."
    )
    _manual_screenshot(15)
    st.write(
        "The heatmap displays the clustered binary overlap matrix. The left row "
        "annotation identifies prototype clusters, and the top annotation shows "
        "the sample groups."
    )
    _manual_screenshot(16)
    st.write(
        "Select a reference database in Step 3 and run prototype marker discovery. "
        "PeakSig evaluates every prototype independently against the remaining "
        "clustered loci."
    )
    _manual_screenshot(17)
    st.write(
        "For histone collections, a modification can be selected as the Target "
        "Factor and results can be grouped by organ or another annotation."
    )
    _manual_screenshot(18)
    st.write(
        "Prototype-specific tabs summarize enrichment as boxplots; the overview "
        "provides a cross-cluster comparison."
    )
    _manual_screenshot(19)
    st.write(
        "Step 4 adds focused factor co-localization. Choose factors from the "
        "selected reference database and build the focused matrix."
    )
    _manual_screenshot(20)
    st.write(
        "PeakSig preserves the locus subset, row order, column order, and prototype "
        "colors from the binary heatmap, then displays selected-factor overlaps "
        "alongside it."
    )
    _manual_screenshot(21)


def _render_pseudobulk_tutorial() -> None:
    st.subheader("[Pseudo]bulk Profiling")
    st.write(
        "This workflow clusters a continuous locus-by-sample signal matrix and "
        "annotates the resulting peak groups. Provide normalized or otherwise "
        "comparable input values. PeakSig analyzes the 15,000 most variable loci "
        "by default, with a maximum of 30,000."
    )
    st.warning(
        "Provide a quality-controlled continuous signal matrix generated upstream. "
        "PeakSig does not perform read preprocessing, normalization, peak calling, "
        "or differential-accessibility testing.",
        icon="⚠️",
    )
    st.write(
        "Upload the matrix, optionally upload sample annotations or infer groups "
        "from column-name prefixes, and click **Load Matrix & Metadata**."
    )
    _manual_screenshot(22)
    st.write(
        "Adjust the low-signal and low-variance thresholds to remove uninformative "
        "regions. Set the number of loci retained for clustering."
    )
    _manual_screenshot(23)
    st.write(
        "Choose K-means or DynamicTreeCut, configure the algorithm-specific "
        "parameters, and run clustering."
    )
    _manual_screenshot(24)
    st.write(
        "The heatmap shows the filtered continuous-signal matrix. Rows are ordered "
        "and grouped by peak cluster, and the top annotation displays sample groups."
    )
    _manual_screenshot(25)
    st.write(
        "Select a reference database in Step 4 and run enrichment for each peak "
        "cluster."
    )
    _manual_screenshot(26)
    st.write("Cluster-specific tabs summarize enrichment as boxplots.")
    _manual_screenshot(27)
    st.write(
        "Step 5 adds focused factor co-localization. Choose factors from the "
        "selected reference collection and build the focused matrix."
    )
    _manual_screenshot(28)
    st.write(
        "PeakSig preserves the locus subset, row and column order, and cluster "
        "colors from the continuous heatmap, then displays selected-factor "
        "overlaps alongside it."
    )
    _manual_screenshot(29)


def _render_input_formats() -> None:
    st.subheader("Accepted inputs")
    st.markdown(
        """
#### Genomic regions

- BED, narrowPeak, and broadPeak files are accepted where an uploader requests genomic regions.
- The first three tab-separated fields must be chromosome, zero-based start, and end.
- Extra BED fields are accepted, but PeakSig overlap calculations use the first three coordinate fields.
- Use `chr1`, `chr2`, …, `chrX` chromosome naming and human **hg38** coordinates for enrichment workflows.
- Blank lines, comments beginning with `#`, and BED `track`/`browser` lines are ignored.
- Single-base positions are valid BED intervals and must be encoded as `end = start + 1`.

```text
chr1\t5683135\t5683137\tlocus_1
chr1\t10504617\t10504619\tlocus_2
```

For the Epigenetic Context Explorer, users may alternatively upload a pre-filtered hg38 VCF. VCF `POS` is interpreted as one-based and converted to a BED interval using the REF allele span.

#### Gene lists

Gene-Centric Enrichment accepts pasted gene symbols or TXT, CSV, and TSV uploads for target genes and, optionally, background genes. Use one current human gene symbol per line or put symbols in a `Symbol` column. Pasted and uploaded symbols in the same panel are combined and deduplicated. Unmatched symbols are reported, and target genes are excluded from the background. If you leave the background blank, PeakSig uses all other GENCODE genes.

#### Binary pattern matrices

Pattern Enrichment accepts multiple BED files or a precomputed peak-by-sample matrix. Matrix rows represent genomic regions and columns represent samples/groups; values should indicate presence or absence.

#### Continuous bulk or pseudobulk matrices

[Pseudo]bulk Profiling accepts a peak-by-sample signal matrix. Peak coordinates must identify each row. Values should already be comparable across samples; PeakSig does not replace upstream normalization, batch correction, replicate-aware testing, or differential-accessibility analysis.

#### Optional sample annotations

Metadata tables should contain a sample identifier matching matrix columns or uploaded filenames. Additional columns can describe cohort, cell type, lineage, condition, donor, or display labels.
        """
    )
    st.warning(
        "Do not mix genome builds. A syntactically valid hg19 BED analyzed against hg38 "
        "references can return plausible but incorrect biological results.",
        icon="⚠️",
    )


def _workflow_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("Reference Enrichment", "One or more region sets", "Rank matching reference tracks and biological groups"),
            ("Gene-Centric Enrichment", "Target gene symbols; optional background genes", "Compare target gene regions with a supplied or default gene background"),
            ("Locus Explorer", "One coordinate window or gene", "Inspect direct local overlaps and consistency across tracks"),
            ("Pattern Enrichment", "BED sets or binary matrix", "Discover recurrent binary patterns and annotate peak prototypes"),
            ("[Pseudo]bulk Profiling", "Continuous peak-by-sample matrix", "Filter, cluster, and annotate quantitative peak signatures"),
            ("Epigenetic Context Explorer", "Coordinate file", "Build a locus-by-track matrix and discover or test locus groups"),
            ("Genome Build Conversion", "BED-like intervals", "Convert coordinates between supported genome assemblies"),
            ("TCGA Expression Explorer", "Human gene symbol", "Explore pan-cancer expression and available survival associations"),
        ],
        columns=["Workflow", "Primary input", "Main question"],
    )


def _render_workflows() -> None:
    st.subheader("Choosing an analysis")
    st.dataframe(_workflow_table(), hide_index=True, width="stretch")

    workflow = st.selectbox(
        "Workflow details",
        options=_workflow_table()["Workflow"].tolist(),
        key="manual_workflow_detail",
        help="Select a PeakSig workflow to view its purpose and expected outputs.",
    )
    details = {
        "Reference Enrichment": (
            "Runs track-level enrichment for each uploaded region set. Use factor and "
            "annotation grouping to summarize related reference tracks. Replicated groups "
            "are shown as boxplots; single-observation references are shown as bars."
        ),
        "Gene-Centric Enrichment": (
            "Maps target and background genes to GENCODE v49 promoter or gene-body regions. "
            "Supply a custom background or use all other GENCODE genes. Interpret results as differential "
            "overlap between the target and selected background, which should match the "
            "biological question."
        ),
        "Locus Explorer": (
            "Queries a window of at most 5 Mb by coordinate or gene symbol. Counts describe "
            "reference tracks that physically intersect the window; Jaccard values quantify "
            "interval alignment. This is descriptive and is not an enrichment test over many loci."
        ),
        "Pattern Enrichment": (
            "Builds or ingests a binary peak-by-sample matrix, assigns recurrent accessibility "
            "patterns, and submits prototype peak sets to PeakSig. Use sample metadata to label "
            "patterns, but do not interpret exploratory clusters as formal differential-accessibility results."
        ),
        "[Pseudo]bulk Profiling": (
            "Filters a continuous matrix by signal and variance, clusters retained peaks, and "
            "annotates cluster BED sets. Constant or non-finite features are handled explicitly. "
            "Results depend on the comparability and normalization of the uploaded profiles."
        ),
        "Epigenetic Context Explorer": (
            "Creates a binary locus-by-reference matrix. Unsupervised analysis discovers locus "
            "subsets; supervised analysis compares supplied groups. Display sampling limits only "
            "the heatmap. Motif overlay reports direct sequence motif presence and is not a motif-enrichment test."
        ),
        "Genome Build Conversion": (
            "Uses chain-based coordinate conversion between supported human, mouse, and fly "
            "assemblies. Always inspect mapped and unmapped counts and download the converted BED."
        ),
        "TCGA Expression Explorer": (
            "Displays gene-expression distributions across available TCGA cohorts and exploratory "
            "survival stratification when clinical data are available. Associations are descriptive "
            "and are not adjusted clinical prognostic models."
        ),
    }
    st.info(details[workflow])


def _render_interpretation() -> None:
    st.subheader("How to interpret PeakSig results")
    metrics = pd.DataFrame(
        [
            ("Observed Hits", "Number of query regions overlapping the reference track", "More hits can reflect either biological agreement or large/dense reference tracks."),
            ("Odds ratio", "Enrichment effect size from the genomic overlap contingency table", "Above 1 indicates enrichment; below 1 indicates depletion. Inspect confidence through counts and adjusted significance."),
            ("Log2 odds ratio", "Base-2 logarithm of the odds ratio", "0 is neutral; +1 and -1 correspond to twofold enrichment and depletion."),
            ("Fisher p-value", "Right-tailed Fisher exact-test probability", "Small values provide evidence against random overlap under the model but do not measure biological importance."),
            ("FDR q-value", "Multiple-testing-adjusted Fisher p-value", "Use for track-level discovery control; report the threshold and number of tests."),
            ("GIGGLE score", "−log10(p) × log2(odds ratio)", "Combines statistical evidence and direction/effect. Positive is enriched; negative is depleted. Compare with counts and odds ratio."),
            ("Global Jaccard", "Overlap bases divided by union bases over the full query and track", "Higher values mean stronger geometric agreement, but broad intervals can affect it."),
            ("Local Jaccard", "Jaccard calculated in the refined candidate context", "Useful for local alignment; it is not directly interchangeable with global Jaccard."),
        ],
        columns=["Result", "Meaning", "Interpretation caution"],
    )
    st.dataframe(metrics, hide_index=True, width="stretch")

    st.markdown(
        """
#### Boxplots, points, and bars

- Each point is an individual reference track/sample contributing to a biological label.
- The box summarizes the replicated track distribution; it does not represent replication in the uploaded experiment.
- ENCODE point fill can encode `classification`, while borders can encode cancer status.
- Splitting boxes by cancer status or classification is descriptive. Rank-sum brackets are shown only for significant comparisons meeting the selected minimum subgroup size.
- The **minimum samples per boxplot row** setting hides under-supported labels from the plot; it does not alter the downloaded complete result table.
- CATlas and Fetal Lung have one track per cell type and therefore use bars rather than artificial boxes.

#### Heatmaps

- In binary overlap heatmaps, a filled cell means that the locus intersects the reference track; it does not quantify binding strength.
- Row/column subsampling controls visualization size only unless a control explicitly says it filters the analysis.
- Unsupervised clusters are exploratory patterns. Validate them through counts, metadata coherence, enrichment stability, and independent biological evidence.

#### Motif overlays

- A motif cell indicates that the selected sequence motif passed the chosen match threshold in that locus after any requested coordinate extension.
- Motif presence is not equivalent to transcription-factor binding or activity.
- Thresholds are score-stringency controls, not percentages of sites expected to contain a motif.
        """
    )


def _render_references(*, key_prefix: str = "manual") -> None:
    st.subheader("Reference collections available in this installation")
    rows = []
    for name, entry in db_config.items():
        detail = _reference_collection_detail(name)
        rows.append(
            {
                "Reference": name,
                "Biological context": entry.get("context", "Unspecified"),
                "Assay": entry.get("assay", "Unspecified"),
                "Reference type": entry.get("reference_type", "Unspecified"),
                "Accessed": detail.get("accessed", "Not specified"),
                "Version": detail.get("version", "Not specified"),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        """
Choose references based on the biological hypothesis rather than the expected answer. Mixed collections are useful for discovery; cancer-only and normal/developmental collections provide more focused comparisons. Track-level metadata are used for factor, tissue, subtype, classification, and disease-context groupings when available.

The database selector exposes biological context first so cancer and normal/developmental references can be distinguished. Reference track counts and coverage vary substantially between collections; scores should therefore be interpreted within the selected database rather than as directly standardized measurements across databases.
        """
    )

    st.markdown("#### Collection preparation and source")
    collection_name = st.selectbox(
        "Reference collection details",
        options=list(db_config),
        key=f"{key_prefix}_reference_collection_details",
        help="Select a collection to view its preparation method, release information, and source citation.",
    )
    detail = _reference_collection_detail(collection_name)
    registry_description = str(
        db_config[collection_name].get("description")
        or db_config[collection_name].get("text_description")
        or ""
    ).strip()
    if registry_description:
        st.info(registry_description)
    metadata_col, source_col = st.columns([1, 2], gap="medium")
    with metadata_col:
        st.markdown(f"**Accessed:** {detail.get('accessed', 'Not specified')}")
        st.markdown(f"**Version:** {detail.get('version', 'Not specified')}")
        pubmed_id = detail.get("pubmed_id")
        if pubmed_id:
            st.markdown(
                f"**PubMed:** [PMID {pubmed_id}]"
                f"(https://pubmed.ncbi.nlm.nih.gov/{pubmed_id}/)"
            )
    with source_col:
        st.markdown("**Preparation / analysis steps**")
        st.write(detail.get("analysis", "No additional preparation details are available."))
        if detail.get("notes"):
            st.caption(detail["notes"])
        if detail.get("citation"):
            st.markdown("**Reference**")
            st.write(detail["citation"])

    st.markdown("#### ENCODE track metadata")
    st.write(
        "Download the track-level sample annotations used for the three ENCODE reference collections."
    )
    download_columns = st.columns(len(ENCODE_METADATA_DOWNLOADS), gap="small")
    for column, (label, filename) in zip(download_columns, ENCODE_METADATA_DOWNLOADS):
        metadata_file = ENCODE_METADATA_DIR / filename
        with column:
            if metadata_file.is_file():
                file_stat = metadata_file.stat()
                st.download_button(
                    f"Download {label}",
                    data=_download_file_bytes(
                        str(metadata_file),
                        file_stat.st_size,
                        file_stat.st_mtime_ns,
                    ),
                    file_name=filename,
                    mime="text/tab-separated-values",
                    key=f"{key_prefix}_download_{metadata_file.stem}",
                    width="stretch",
                )
            else:
                st.warning(f"{label} is unavailable in this installation.")

    st.markdown("#### Cistrome track metadata")
    st.write(
        "Download the complete annotated track table shared by the Cistrome transcription-factor, "
        "histone-modification, and chromatin-accessibility collections."
    )
    if CISTROME_METADATA_FILE.is_file():
        cistrome_stat = CISTROME_METADATA_FILE.stat()
        st.download_button(
            "Download annotated Cistrome metadata (all collections)",
            data=_download_file_bytes(
                str(CISTROME_METADATA_FILE),
                cistrome_stat.st_size,
                cistrome_stat.st_mtime_ns,
            ),
            file_name=CISTROME_METADATA_FILE.name,
            mime="text/csv",
            key=f"{key_prefix}_download_cistrome_all_modalities",
            width="stretch",
        )
    else:
        st.warning("The combined Cistrome metadata table is unavailable in this installation.")


def _render_reproducibility() -> None:
    st.subheader("Reproducibility, privacy, and scientific scope")
    st.markdown(
        """
#### Reproducible analysis

- Record the PeakSig release/commit, reference database name and version, genome assembly, input BED files, filters, grouping fields, plotting metric, random seed, and all clustering settings.
- Download full tables and matrix/annotation bundles. Figures alone are not sufficient to reproduce an analysis.
- Randomized backgrounds and display sampling use fixed seeds where stated in the interface.
- Keep original interval files and upstream analysis parameters with the exported PeakSig results.

#### Input-data responsibility

PeakSig assumes that supplied regions are biologically and technically valid. It does not replace preprocessing, quality control, normalization, peak calling, replicate-aware modeling, donor/batch correction, or differential-accessibility testing. For pseudobulk analyses, validate library depth, cell number, sample comparability, and upstream normalization before upload.

#### Privacy

This local build processes files on the local computer. Before public deployment, the hosted service must publish its retention policy, restrict results to the submitting user, use HTTPS, avoid tracking cookies, and document whether uploads and temporary results are deleted.

#### Limitations

- Reference collections are incomplete and unevenly sampled across tissues, factors, assays, and disease states.
- Genomic overlap does not establish causality, direct regulation, or cell-state identity.
- Closely related or duplicated reference tracks can create correlated evidence.
- Very short loci may require biologically justified extension for sequence-motif scanning, but extension changes the tested sequence.
- Exploratory clustering and survival plots require independent validation.
        """
    )


def _render_troubleshooting() -> None:
    st.subheader("Troubleshooting & support")
    issues = {
        "No overlaps or unexpectedly few results": (
            "Confirm hg38, `chr` chromosome names, start < end, and tab-separated columns. "
            "Lower display filters only after checking that the selected reference is relevant."
        ),
        "Most tracks are unannotated": (
            "The database track names/IDs must match its mapping table. Download raw results "
            "and compare `track_id` and `track_name` with the annotation file."
        ),
        "A plot shows fewer rows than the table": (
            "Check Top Factors/Groups, minimum samples per row, minimum overlap, factor selection, "
            "and heatmap display limits. These presentation controls usually leave full downloads intact."
        ),
        "Log scale fails or looks different": (
            "GIGGLE scores can be zero or negative. PeakSig uses the documented non-negative "
            "transformation plus one for log display; use linear scale when direction is important."
        ),
        "Heatmap is slow or exceeds browser message limits": (
            "Reduce displayed loci/tracks or use reproducible sampling. Export the complete matrix "
            "for full downstream analysis rather than forcing a very large interactive figure."
        ),
        "Motif expected from HOMER is absent": (
            "Check the exact motif model, genome build, scanned interval width, strand handling, "
            "background assumptions, and match threshold. Direct motif presence and enrichment "
            "against a background answer different questions."
        ),
    }
    for title, explanation in issues.items():
        st.markdown(f"#### {title}")
        st.write(explanation)

    st.markdown(
        """
#### Reporting a problem

Include the workflow name, browser and operating system, PeakSig version/commit, selected database, input format, parameter values, complete error message, and a minimal non-sensitive example. Do not send controlled or identifiable genomic data through an unsecured channel.

#### Citation and licence

The formal PeakSig citation, source-code URL, licence, server contact, database release dates, and third-party software/data citations should be displayed here before public release. These publication details are deployment-specific and must not be invented by the application.
        """
    )


def _render_option_explanations() -> None:
    """Explain the main controls using the labels shown in the current interface."""
    option_topics = (
        (
            "Reference collection selection",
            """
**Biological context** helps identify collections containing normal, cancer-related, or mixed samples. **Assay / content** further narrows the collections by data type, while **Reference database** selects the collection used for analysis.

**Filter: Min peaks in Database Track** excludes reference tracks containing fewer indexed peaks than the selected threshold; the default is 1,000. **Min samples per Factor/Label** excludes factors or labels represented by fewer tracks than the selected value; the default of 1 applies no effective filtering.
            """,
        ),
        (
            "Refine factor and sample annotations",
            """
PeakSig initially displays enrichment results grouped by factor. **Target Factor** can restrict the results to one assay or factor, such as H3K27ac, and **Grouping Annotation** determines how those results are organized, for example by `broad_organ`, `level_1_system`, `level_2_system`, or `level_3_system`.

In Reference Enrichment, Pattern Enrichment, [Pseudo]bulk Profiling, and Epigenetic Context, open **Annotation filters** for **Filter Grouping Annotation** and **Filter categories to keep**. Reference Enrichment also places the cancer and classification filters there when available. These controls narrow what is plotted without rerunning enrichment. The separate **Plot settings** panel controls how results are drawn.
            """,
        ),
        (
            "Enrichment plot settings",
            """
**Select Plotting Metric** chooses between the GIGGLE score and log2 odds ratio. **Show sample points** controls whether individual reference tracks are displayed, while **Point appearance** switches between metadata-based and monochrome coloring. With metadata colors, sample classification controls point fill and cancer status controls point borders.

**Box layer** places boxes behind the points or draws highly transparent boxes over them. **Extreme values** displays or hides points beyond the standard 1.5×IQR whiskers without removing them from the results, and **Value-axis scale** selects a linear or logarithmic display.

**Split boxes by** separates boxes by cancer status or sample classification when those annotations are available. **Minimum samples per subgroup** requires at least three or five observations in each subgroup before a rank-sum comparison is calculated.
            """,
        ),
        (
            "Reference Enrichment co-localization",
            """
The co-localization analysis examines whether selected reference factors overlap the same loci in an uploaded BED file. **Input BED file** selects the query dataset, and **Factors / labels from database** selects up to 10 factors.

**Clustering method** can use K-means, Dynamic Tree Cut, or pattern ordering without cluster assignment. K-means uses **Number of clusters (k)** to define the requested cluster count. **Exclude loci with zero overlap** is on by default. It removes loci without overlap in any displayed factor or annotation category before clustering and excludes them from the summaries and downloads. Uncheck it to keep all unique query loci.

Heatmaps with more than 15,000 loci or one million overlap cells are rendered as static images using TileSig when installed. The image is limited by pixel resolution; the matrix download contains the exact values for every retained locus.
            """,
        ),
        (
            "Dynamic Tree Cut settings",
            """
**Cut Criterion** determines how the hierarchical tree is divided: **Tree Height** uses a distance threshold, **Target Count** requests an approximate maximum number of clusters, and **Local Jump** separates branches that differ from their local tree neighborhood. **Cut Height**, **Target (k)**, or **Inconsistency** sets the threshold used by the selected criterion.

**Linkage** determines how distances between groups are calculated. **DeepSplit Sensitivity** controls additional subdivision of large branches, and **Min Cluster/Prototype Size** defines the smallest group retained independently. **Merge Pruned to Nearest** reassigns members of undersized groups to the most similar retained cluster, while **Analysis/Random Seed** makes downsampling and stochastic steps reproducible.

In [Pseudo]bulk Profiling, Dynamic Tree Cut uses 15,000 peaks by default and accepts at most 25,000 peaks. Pattern Enrichment fits distinct binary profiles, as described below. Reference Enrichment co-localization fits the hierarchical tree on up to 5,000 evenly spaced loci to bound memory use and assigns remaining loci to the nearest fitted cluster by overlap profile.
            """,
        ),
        (
            "Pattern Enrichment prototype fitting",
            """
After the active-sample filters, identical binary rows are counted once for fitting. **Maximum patterns to analyze** fits the most frequent distinct patterns (20,000 by default and in both examples, up to 25,000). K-means fits the binary values without PCA and weights each fitted pattern by its peak count. Dynamic Tree Cut uses PCA and hierarchical linkage on fitted patterns; the default **Cut Height** is 0.85, the default **DeepSplit Sensitivity** is 0, and **Min Prototype Size** is measured in represented peaks, not distinct patterns.

Each out-of-fit pattern is compared to the fitted patterns using **Jaccard similarity** (shared active samples divided by samples active in either pattern). The two best scores must come from different prototypes to count as a close call. By default, a match must have similarity of at least 0.50 and lead the next prototype by more than 0.05; weak or ambiguous patterns are retained as **Unassigned (0)** and excluded from prototype enrichment. Exact fitted patterns keep their fitted labels unless pruned.

The full heatmap retains all eligible peaks. With more than 2,000 rows, PeakSig uses a static image (TileSig when installed). **Download Patterns & Counts** provides the distinct binary signatures and their counts, while peak assignments include prototype labels and assignment confidence.
            """,
        ),
        (
            "Pseudobulk dynamic signal filtering",
            """
**Signal Metric** summarizes every peak using its maximum or mean signal across samples. **Cutoff Method** can retain peaks above a selected percentile, estimate a data-driven elbow, or apply a fixed numerical threshold.

**Variance Metric** measures between-sample variability using standard deviation, variance, or median absolute deviation. Its **Cutoff Method** removes peaks with insufficient variability. **Min Samples Above Signal Cutoff** requires a peak to exceed the signal threshold in at least the selected number of samples, and **Keep Top Variable Peaks** retains the most variable qualifying peaks for clustering, with a default of 15,000 and a maximum of 25,000.
            """,
        ),
        (
            "Gene input and BED generation",
            """
Users can paste or upload a gene list and choose **Promoter Only (TSS)** or **Full Gene Body** under **BED Generation**. **Upstream** and **Downstream** specify the flanking sequence included around the transcription start site or the orientation-aware gene boundaries.
            """,
        ),
        (
            "Locus Explorer factor selection",
            """
Locus Explorer initially summarizes binding or activity by factor. **Target Factor** restricts the results to a selected assay or factor, while **Grouping Annotation** determines how the results are organized. **Filter Grouping Annotation** and **Filter categories to keep** restrict the summary to selected annotation categories.

**Min total tracks per factor** removes categories supported by too few reference tracks, and **Number of top categories** limits the displayed rows. **Split summary bars by** can compare cancer status or available source and sample-class annotations.
            """,
        ),
    )
    for label, explanation in option_topics:
        with st.expander(label):
            st.markdown(explanation)


def render_manual(tab_container, show_header: bool = True) -> None:
    with tab_container:
        if show_header:
            st.header("📖 PeakSig Manual & Tutorials")
            st.info("Inputs, workflows, result interpretation, reproducibility, and troubleshooting.")

        with st.expander("Input formats"):
            _render_input_formats()

        st.markdown("### Workflow examples")
        workflow_renderers = (
            ("Reference Enrichment", _render_reference_tutorial),
            ("Gene-Centric Enrichment", _render_gene_tutorial),
            ("Locus Explorer", _render_locus_tutorial),
            ("Pattern Enrichment", _render_pattern_tutorial),
            ("[Pseudo]bulk Profiling", _render_pseudobulk_tutorial),
        )
        for label, renderer in workflow_renderers:
            with st.expander(label):
                renderer()

        st.markdown("### Table explanations")
        _render_table_explanations()

        st.markdown("### Visualization explanations")
        _render_visualization_explanations()

        st.markdown("### Option explanations")
        _render_option_explanations()

        remaining_renderers = (
            ("Interpreting results", _render_interpretation),
            ("Reference collections", _render_references),
            ("Reproducibility & limitations", _render_reproducibility),
            ("Troubleshooting & support", _render_troubleshooting),
        )
        for label, renderer in remaining_renderers:
            with st.expander(label):
                renderer()

