"""Standalone dbSNP rsID-to-hg38 BED conversion utility."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import genome_resource_path
from peaksig.ui_shell import persistent_file_uploader
from peaksig.variant_inputs import VariantInputError, parse_rsid_text, rsids_to_bed


RSID_LOOKUP_PATH = Path(genome_resource_path("rsid_lookup", "hg38"))


def _uploaded_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    try:
        return uploaded_file.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise VariantInputError("The uploaded rsID list must be a UTF-8 text, CSV, or TSV file.") from exc


def render_rsid_converter(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("rsID to BED Conversion")
            st.caption("Map dbSNP rsIDs to expanded human hg38 BED intervals.")

        st.info(
            "Paste or upload dbSNP rsIDs. Coordinates are resolved with the bundled hg38 dbSNP "
            "lookup and expanded independently upstream of the variant start and downstream of its end."
        )

        input_col, settings_col = st.columns(2, vertical_alignment="top")
        with input_col:
            with st.container(border=True):
                st.subheader("rsID input")
                pasted_text = st.text_area(
                    "Paste dbSNP rsIDs",
                    key="rsid_input_text",
                    height=180,
                    placeholder="rs8030394\nrs62192052\nrs13258434",
                    help="Separate rsIDs with new lines, spaces, commas, or semicolons.",
                )
                uploaded_file = persistent_file_uploader(
                    "Upload rsID list",
                    key="rsid_input_file",
                    type=["txt", "csv", "tsv"],
                    help="Upload a UTF-8 text, CSV, or TSV file containing dbSNP rsIDs.",
                )

        with settings_col:
            with st.container(border=True):
                st.subheader("Coordinate expansion")
                upstream_bp = int(st.number_input(
                    "Upstream of start (bp)",
                    min_value=0,
                    max_value=1_000_000,
                    value=25,
                    step=5,
                    key="rsid_upstream_bp",
                    help="Bases subtracted from the zero-based dbSNP interval start.",
                ))
                downstream_bp = int(st.number_input(
                    "Downstream of end (bp)",
                    min_value=0,
                    max_value=1_000_000,
                    value=25,
                    step=5,
                    key="rsid_downstream_bp",
                    help="Bases added after the dbSNP interval end; this retains deletion spans.",
                ))
                st.caption("Output assembly: human hg38 · BED coordinates are zero-based and half-open.")

        try:
            combined_text = "\n".join(
                value for value in (pasted_text, _uploaded_text(uploaded_file)) if value.strip()
            )
            input_error = None
        except VariantInputError as exc:
            combined_text = ""
            input_error = str(exc)
            st.error(input_error)

        if st.button(
            "Convert rsIDs to BED",
            type="primary",
            key="rsid_convert_run",
            disabled=not combined_text.strip() or input_error is not None,
            width="stretch",
        ):
            try:
                identifiers = parse_rsid_text(combined_text)
                resolved = rsids_to_bed(
                    combined_text,
                    RSID_LOOKUP_PATH,
                    upstream_bp=upstream_bp,
                    downstream_bp=downstream_bp,
                )
                mapped_ids = {
                    alias
                    for record in resolved.records
                    for alias in str(record["name"]).split(";")
                }
                missing_ids = [
                    f"rs{identifier}" for identifier in identifiers
                    if f"rs{identifier}" not in mapped_ids
                ]
                st.session_state["rsid_conversion_result"] = {
                    "bed": resolved.bed_bytes,
                    "records": pd.DataFrame(resolved.records),
                    "input_count": len(identifiers),
                    "mapped_id_count": len(mapped_ids),
                    "missing": missing_ids,
                    "warning": resolved.warning,
                    "upstream_bp": upstream_bp,
                    "downstream_bp": downstream_bp,
                }
            except VariantInputError as exc:
                st.session_state.pop("rsid_conversion_result", None)
                st.error(str(exc))

        result = st.session_state.get("rsid_conversion_result")
        if not result:
            return

        st.divider()
        metric_input, metric_mapped, metric_intervals = st.columns(3)
        metric_input.metric("Unique input rsIDs", f"{result['input_count']:,}")
        metric_mapped.metric("Mapped rsIDs", f"{result['mapped_id_count']:,}")
        metric_intervals.metric("BED intervals", f"{len(result['records']):,}")

        if result.get("warning"):
            st.warning(result["warning"])
        else:
            st.success("All supplied rsIDs were mapped to hg38 coordinates.")

        records = result["records"].copy()
        display_columns = [
            "name", "chrom", "start", "end", "original_start", "original_end",
            "upstream_bp", "downstream_bp",
        ]
        st.dataframe(
            records[[column for column in display_columns if column in records.columns]],
            width="stretch",
            hide_index=True,
        )

        bed_col, mapping_col = st.columns(2)
        bed_col.download_button(
            "Download hg38 BED",
            data=result["bed"],
            file_name="PeakSig_rsID_hg38.bed",
            mime="text/tab-separated-values",
            type="primary",
            key="rsid_download_bed",
            width="stretch",
        )
        mapping_col.download_button(
            "Download mapping table (.CSV)",
            data=records.to_csv(index=False).encode("utf-8"),
            file_name="PeakSig_rsID_hg38_mapping.csv",
            mime="text/csv",
            key="rsid_download_mapping",
            width="stretch",
        )

        if result.get("missing"):
            with st.expander(f"Unmapped rsIDs ({len(result['missing']):,})", expanded=False):
                st.code("\n".join(result["missing"]))
