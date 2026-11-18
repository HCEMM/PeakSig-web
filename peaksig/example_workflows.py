"""Packaged PeakSig examples and helpers for reproducible workflow demos."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from io import BytesIO
from pathlib import Path
import re
from typing import Iterable, Mapping
from zipfile import ZIP_DEFLATED, ZipFile

import streamlit as st

from peaksig.ui_shell import WORKFLOW_UPLOAD_STORE_KEY


APP_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROOT = APP_ROOT / "example_files"
EXAMPLE_HIGHLIGHT_STORE_KEY = "_peaksig_example_highlights"


@dataclass(frozen=True)
class ExampleSpec:
    title: str
    aim: str
    input_summary: str
    configured_parameters: str
    files: tuple[str, ...] = ()


EXAMPLES: dict[str, ExampleSpec] = {
    "reference_sclc": ExampleSpec(
        title="SCLC subtype enhancer enrichment",
        aim=(
            "Identify transcription factors enriched in active enhancers from ASCL1-positive "
            "small-cell lung cancer subtypes."
        ),
        input_summary="One SCLC H3K27ac enhancer BED file.",
        configured_parameters="Reference database: Cistrome Tranfac.",
        files=("1_reference_enrichment/ASCL1_H2K27ac_SCLC_s.bed",),
    ),
    "gene_ne50": ExampleSpec(
        title="Neuroendocrine gene enhancer activity",
        aim=(
            "Examine enhancer activity near neuroendocrine genes used to distinguish "
            "neuroendocrine and non-neuroendocrine SCLC tumors."
        ),
        input_summary="Twenty-five genes from the NE50 signature (PMID: 29535911).",
        configured_parameters=(
            "Reference database: ENCODE Histone; factor: H3K27ac; grouping: broad_organ."
        ),
        files=("2_gene_centric/NE_genes_from_NE50.txt",),
    ),
    "locus_ascl1": ExampleSpec(
        title="ASCL1 locus enhancer activity",
        aim="Identify organ-specific H3K27ac enrichment at the ASCL1 locus.",
        input_summary="chr12:102,955,000-102,963,000.",
        configured_parameters="Reference database: ENCODE Histone; factor: H3K27ac.",
        files=("3_locus_explorer/ASCL1_locus.txt",),
    ),
    "pattern_tf": ExampleSpec(
        title="LUAD versus LUSC transcription-factor patterns",
        aim=(
            "Identify differential regulatory peak patterns between lung adenocarcinoma "
            "and lung squamous cell carcinoma and annotate their transcription factors."
        ),
        input_summary=(
            "Peak-calling BED files for five TCGA-LUAD and five TCGA-LUSC samples "
            "(PMID: 30361341)."
        ),
        configured_parameters=(
            "Infer cohort from filenames; k-means with 2 clusters; Cistrome Tranfac; "
            "minimum 3 samples per plotted row; focused factors TTF1 and TP63."
        ),
        files=tuple(
            f"4_pattern_enrichment/{path.name}"
            for path in sorted((EXAMPLE_ROOT / "4_pattern_enrichment").glob("*.bed"))
        ),
    ),
    "pattern_histone": ExampleSpec(
        title="LUAD versus LUSC H3K27ac patterns",
        aim=(
            "Identify differential regulatory peak patterns between lung adenocarcinoma "
            "and lung squamous cell carcinoma and compare their enhancer contexts."
        ),
        input_summary=(
            "Peak-calling BED files for five TCGA-LUAD and five TCGA-LUSC samples "
            "(PMID: 30361341)."
        ),
        configured_parameters=(
            "Infer cohort from filenames; k-means with 2 clusters; ENCODE Histone; "
            "factor H3K27ac; broad_organ grouping; split boxplots by cancer status."
        ),
        files=tuple(
            f"4_pattern_enrichment/{path.name}"
            for path in sorted((EXAMPLE_ROOT / "4_pattern_enrichment").glob("*.bed"))
        ),
    ),
    "pseudobulk_nsclc": ExampleSpec(
        title="LUAD versus LUSC quantitative regulatory patterns",
        aim=(
            "Identify differential quantitative peak-signal patterns between lung "
            "adenocarcinoma and lung squamous cell carcinoma and annotate their drivers."
        ),
        input_summary=(
            "Quantified signal over merged TCGA-LUAD and TCGA-LUSC peaks "
            "(PMID: 30361341)."
        ),
        configured_parameters=(
            "Infer cohort from filenames; Cistrome Tranfac; focused factors TP63, TP73, "
            "TTF1 and FOXA1."
        ),
        files=("5_pseudobulk/TCGA_NSCLC_variable_sites.tsv",),
    ),
    "context_prostate": ExampleSpec(
        title="Prostate cancer risk-locus context",
        aim=(
            "Identify prostate cancer risk loci with prostate-selective enhancer activation "
            "and examine overlapping transcription factors."
        ),
        input_summary=(
            "Prostate cancer risk loci from PMID: 37945903, converted to human hg38 with PeakSig."
        ),
        configured_parameters=(
            "Supervised workflow; ENCODE Histone; factor H3K27ac; Organ grouping; target "
            "categories prostate gland and epithelium,prostate gland."
        ),
        files=("6_epigenetic_context/prostate_risk_loci_hg19_nat_gen_2023.hg38.bed",),
    ),
    "context_prostate_rsids": ExampleSpec(
        title="Prostate cancer risk-locus context from dbSNP IDs",
        aim=(
            "Identify prostate cancer risk loci with prostate-selective enhancer activation "
            "and examine overlapping transcription factors."
        ),
        input_summary=(
            "451 prostate cancer risk-locus dbSNP identifiers pasted and resolved to hg38 "
            "with the bundled dbSNP lookup."
        ),
        configured_parameters=(
            "Supervised workflow; ENCODE Histone; factor H3K27ac; Organ grouping; target "
            "categories prostate gland and epithelium,prostate gland."
        ),
        files=("6_epigenetic_context/prostate_risk_loci_rsids.txt",),
    ),
}


def example_paths(example_id: str) -> list[Path]:
    """Return validated packaged files for an example."""
    spec = EXAMPLES[example_id]
    paths = [EXAMPLE_ROOT / relative_path for relative_path in spec.files]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing packaged PeakSig example file(s): " + ", ".join(missing))
    return paths


def example_text(example_id: str) -> str:
    """Read the single text-like input associated with an example."""
    paths = example_paths(example_id)
    if len(paths) != 1:
        raise ValueError(f"Example {example_id!r} does not have exactly one text input.")
    return paths[0].read_text(encoding="utf-8").strip()


@st.cache_data(show_spinner=False)
def example_download_payload(example_id: str) -> tuple[bytes, str, str]:
    """Return packaged example data, preserving single files and zipping file sets."""
    paths = example_paths(example_id)
    if len(paths) == 1:
        path = paths[0]
        suffix = path.suffix.lower()
        mime = {
            ".bed": "text/plain",
            ".broadpeak": "text/plain",
            ".narrowpeak": "text/plain",
            ".txt": "text/plain",
            ".tsv": "text/tab-separated-values",
            ".csv": "text/csv",
        }.get(suffix, "application/octet-stream")
        return path.read_bytes(), path.name, mime

    buffer = BytesIO()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, arcname=path.name)
    return buffer.getvalue(), f"peaksig_{example_id}_example.zip", "application/zip"


def render_example_download(example_id: str, *, label: str = "Download example") -> None:
    """Render a download control for the files used by a packaged example."""
    data, file_name, mime = example_download_payload(example_id)
    st.download_button(
        label,
        data=data,
        file_name=file_name,
        mime=mime,
        width="stretch",
        on_click="ignore",
        help="Download the exact input file(s) used by this example.",
    )


def cache_example_uploads(upload_key: str, example_id: str) -> None:
    """Load packaged inputs into the persistent uploader cache."""
    upload_store = st.session_state.setdefault(WORKFLOW_UPLOAD_STORE_KEY, {})
    upload_store[upload_key] = [
        {
            "name": path.name,
            "type": "text/plain",
            "data": path.read_bytes(),
        }
        for path in example_paths(example_id)
    ]
    # An existing uploader widget would otherwise take precedence over the cache.
    st.session_state.pop(upload_key, None)


def activate_example(
    example_id: str,
    *,
    description_key: str,
    upload_key: str | None = None,
    state_values: Mapping[str, object] | None = None,
    clear_keys: Iterable[str] = (),
    clear_prefixes: Iterable[str] = (),
    clear_upload_keys: Iterable[str] = (),
    pending_keys: Iterable[str] = (),
    highlight_keys: Iterable[str] = (),
) -> None:
    """Configure a packaged example from a Streamlit button callback."""
    if upload_key is not None:
        cache_example_uploads(upload_key, example_id)
    upload_store = st.session_state.setdefault(WORKFLOW_UPLOAD_STORE_KEY, {})
    for stale_upload_key in clear_upload_keys:
        if stale_upload_key != upload_key:
            upload_store.pop(stale_upload_key, None)
            st.session_state.pop(stale_upload_key, None)
    prefixes = tuple(clear_prefixes)
    if prefixes:
        for key in list(st.session_state):
            if key.startswith(prefixes):
                st.session_state.pop(key, None)
    for key in clear_keys:
        st.session_state.pop(key, None)
    for key, value in (state_values or {}).items():
        st.session_state[key] = value
    st.session_state[description_key] = example_id
    highlight_store = st.session_state.setdefault(EXAMPLE_HIGHLIGHT_STORE_KEY, {})
    highlight_store[description_key] = list(dict.fromkeys(highlight_keys))
    for key in pending_keys:
        st.session_state[key] = True


def render_example_highlights(description_key: str) -> None:
    """Highlight controls whose values were configured by the active example."""
    if st.session_state.get(description_key) not in EXAMPLES:
        return
    highlight_store = st.session_state.get(EXAMPLE_HIGHLIGHT_STORE_KEY, {})
    widget_keys = highlight_store.get(description_key, [])
    selectors = []
    for widget_key in widget_keys:
        css_key = re.sub(r"[^a-zA-Z0-9_-]", "-", str(widget_key).strip())
        if css_key:
            selectors.append(f".st-key-{css_key}")
    if not selectors:
        return
    selector_text = ",\n".join(dict.fromkeys(selectors))
    st.markdown(
        f"""
        <style>
        {selector_text} {{
            background: rgba(255, 224, 102, 0.20) !important;
            border-radius: 0.5rem !important;
            outline: 1.5px solid #B83A3A !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 3px rgba(255, 224, 102, 0.10) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_example_banner(description_key: str) -> None:
    """Render the active example description in a neutral grey information band."""
    example_id = st.session_state.get(description_key)
    if example_id not in EXAMPLES:
        return
    render_example_highlights(description_key)
    spec = EXAMPLES[example_id]
    st.markdown(
        f"""
        <div style="background:#F1F3F5;color:#111111;border:1px solid #D7DCE1;
                    border-radius:0.55rem;padding:0.8rem 0.95rem;margin:0.55rem 0 0.9rem;">
          <div style="font-weight:750;margin-bottom:0.35rem;">{escape(spec.title)}</div>
          <div><strong>Aim:</strong> {escape(spec.aim)}</div>
          <div><strong>Input:</strong> {escape(spec.input_summary)}</div>
          <div><strong>Example settings:</strong> {escape(spec.configured_parameters)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
