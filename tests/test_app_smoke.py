import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "peaksig-mpl-test"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "peaksig-cache-test"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "peaksig-numba-test"))

from streamlit.testing.v1 import AppTest

from peaksig.variant_inputs import (
    NormalizedQuery,
    VariantInputError,
    limit_query_loci,
    normalize_uploaded_query,
    parse_rsid_text,
    rsids_to_bed,
    vcf_to_bed,
)
from peaksig.heatmap_display import add_row_group_gaps, top_annotation_colors
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class VariantInputTests(unittest.TestCase):
    def test_bed_like_input_adds_chr_prefix_and_preserves_extra_columns(self):
        query = normalize_uploaded_query(
            "numeric.bed",
            b"# comment\n1\t10\t20\tpeak_a\nchr2\t30\t40\tpeak_b\nMT\t50\t60\tpeak_c\n",
        )
        self.assertEqual(
            query.bed_bytes,
            b"# comment\nchr1\t10\t20\tpeak_a\nchr2\t30\t40\tpeak_b\nchrM\t50\t60\tpeak_c\n",
        )
        self.assertIn("added the 'chr' prefix to 2 chromosome value", query.warning)

    def test_vcf_is_converted_to_zero_based_bed_and_accepts_single_base_variants(self):
        query = vcf_to_bed(
            "variants.vcf",
            b"##fileformat=VCFv4.2\n##reference=GRCh38\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n12\t102955001\trs1\tA\tG\t.\tPASS\t.\n",
        )
        self.assertEqual(query.bed_bytes, b"chr12\t102955000\t102955001\trs1\n")
        self.assertEqual(query.source_format, "VCF")
        self.assertIsNone(query.warning)

    def test_query_locus_limit_rejects_larger_beds_without_explicit_sampling(self):
        query = NormalizedQuery(
            b"# comment\nchr1\t1\t2\ta\nchr2\t3\t4\tb\nchr2\t4\t5\tc\n",
            (),
            "BED-like",
        )
        self.assertEqual(limit_query_loci(query, 3), (query, 3))
        with self.assertRaisesRegex(VariantInputError, "Subsample larger inputs"):
            limit_query_loci(query, 2)

        sampled, original_count = limit_query_loci(query, 2, seed=42)
        self.assertEqual(original_count, 3)
        self.assertEqual(sampled.bed_bytes, b"# comment\nchr1\t1\t2\ta\nchr2\t4\t5\tc\n")
        self.assertEqual(limit_query_loci(query, 2, seed=42), (sampled, 3))

    def test_query_subsampling_keeps_variant_records_aligned_with_bed(self):
        query = vcf_to_bed(
            "variants.vcf",
            b"##fileformat=VCFv4.2\n1\t2\trs1\tA\tG\n1\t4\trs2\tA\tC\n2\t6\trs3\tA\tT\n",
        )
        sampled, original_count = limit_query_loci(query, 2, seed=42)
        self.assertEqual(original_count, 3)
        self.assertEqual(sampled.bed_bytes, b"chr1\t1\t2\trs1\nchr2\t5\t6\trs3\n")
        self.assertEqual([row["name"] for row in sampled.records], ["rs1", "rs3"])
        self.assertEqual(sampled.warning, query.warning)

    def test_dbsnp_ids_are_resolved_with_independent_interval_expansion(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            lookup = Path(tmp) / "dbsnp.parquet"
            pq.write_table(
                pa.table(
                    {
                        "rsid": pa.array([10, 20], type=pa.uint32()),
                        "chr": ["chr1", "chr2"],
                        "start": pa.array([100, 200], type=pa.uint32()),
                        "end": pa.array([102, 201], type=pa.uint32()),
                    }
                ),
                lookup,
            )
            query = rsids_to_bed(
                "rs20, rs10 rs20; rs999",
                lookup,
                upstream_bp=25,
                downstream_bp=30,
            )
        self.assertEqual(parse_rsid_text("rs20, rs10 rs20"), (20, 10))
        self.assertEqual(
            query.bed_bytes,
            b"chr2\t175\t231\trs20\nchr1\t75\t132\trs10\n",
        )
        self.assertEqual(query.source_format, "dbSNP rsIDs")
        self.assertIn("rs999", query.warning)

    def test_dbsnp_coordinate_aliases_are_collapsed_before_matrix_generation(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            lookup = Path(tmp) / "dbsnp.parquet"
            pq.write_table(
                pa.table(
                    {
                        "rsid": pa.array([10, 20, 30], type=pa.uint32()),
                        "chr": ["chr1", "chr1", "chr2"],
                        "start": pa.array([100, 100, 300], type=pa.uint32()),
                        "end": pa.array([101, 101, 301], type=pa.uint32()),
                    }
                ),
                lookup,
            )
            query = rsids_to_bed("rs20 rs10 rs20 rs30", lookup)

        self.assertEqual(len(query.records), 2)
        self.assertEqual(
            query.bed_bytes,
            b"chr1\t75\t126\trs20;rs10\nchr2\t275\t326\trs30\n",
        )
        self.assertIn("Collapsed 1 coordinate-identical dbSNP mapping", query.warning)


class ContextGroupingHelperTests(unittest.TestCase):
    def test_unsupervised_grouping_prefers_organ_when_available(self):
        from views.tab8_gwas import _default_primary_grouping_index

        columns = ["Factor", "broad_organ", "Organ", "classification"]
        selected_index = _default_primary_grouping_index(
            columns,
            "ENCODE Histone",
            prefer_organ=True,
        )
        self.assertEqual(columns[selected_index], "Organ")

    def test_grouping_annotations_normalize_missing_and_numeric_values(self):
        from views.tab8_gwas import _normalize_grouping_annotations

        normalized = _normalize_grouping_annotations(
            [" lung ", np.nan, 3.0, "None"],
            ["a", "b", "c", "d"],
        )
        self.assertEqual(
            normalized.tolist(),
            ["lung", "Unannotated", "3.0", "Unannotated"],
        )

    def test_colocalization_landscape_accepts_mixed_grouping_values(self):
        from views.tab8_gwas import generate_combined_landscape_with_mini_hm

        loci = ["chr1:10-20", "chr1:30-40"]
        main_matrix = pd.DataFrame(
            [[1, 0], [0, 1]],
            index=loci,
            columns=["track_a", "track_b"],
        )
        factor_matrix = pd.DataFrame(
            [[1], [0]],
            index=loci,
            columns=["ar_track"],
        )
        figure = generate_combined_landscape_with_mini_hm(
            main_mat_df=main_matrix,
            main_col_groups=["Lung", np.nan],
            main_group_col_name="Organ",
            tf_sub_mat=factor_matrix,
            tf_col_factors=["AR"],
            ordered_loci=loci,
            selected_factors=["AR"],
            row_clusters_or_classes=[0, 1],
            row_color_map=[
                [0.0, "#E41A1C"],
                [0.5, "#E41A1C"],
                [0.5, "#377EB8"],
                [1.0, "#377EB8"],
            ],
            column_label_font_size=16,
        )
        self.assertGreater(len(figure.data), 0)
        self.assertEqual(figure.layout.xaxis6.tickfont.size, 16)
        self.assertEqual(figure.layout.xaxis8.tickfont.size, 16)


class EnrichmentOutputTests(unittest.TestCase):
    def test_uniform_output_merges_metadata_and_annotations_in_stable_order(self):
        from utils import build_enrichment_display_table, build_enrichment_output

        results = pd.DataFrame(
            {
                "giggle_score": [12.5],
                "track_name": ["GSM123_peaks.bed"],
                "track_id": [7],
                "exact_overlap_query_peaks": [4],
                "Cluster_ID": [2],
            }
        )
        merged_mapping = pd.DataFrame(
            {
                "track_id": [99],
                "track_name": ["GSM123"],
                "display_name": ["Example track"],
                "Factor": ["H3K27ac"],
                "Organ": ["lung"],
                "broad_organ": ["Lung"],
            }
        )
        output = build_enrichment_output(
            results,
            metadata=merged_mapping,
            reference_database="Example database",
        )

        self.assertEqual(
            output.columns[:8].tolist(),
            [
                "Cluster_ID",
                "Reference_Database",
                "track_id",
                "track_name",
                "display_name",
                "Factor",
                "exact_overlap_query_peaks",
                "giggle_score",
            ],
        )
        self.assertEqual(output.loc[0, "Organ"], "lung")
        self.assertEqual(output.loc[0, "broad_organ"], "Lung")
        self.assertNotIn("track_name_x", output.columns)
        self.assertNotIn("track_name_y", output.columns)

        repeated = build_enrichment_output(
            output,
            metadata=merged_mapping,
            reference_database="Example database",
        )
        self.assertEqual(repeated.columns.tolist(), output.columns.tolist())

        display = build_enrichment_display_table(
            output.assign(Cluster="Cluster 2", OR=3.0, Pval=0.02),
            grouping_column="Cluster",
            grouping_label="Peak Group",
        )
        self.assertEqual(display.columns[0], "Peak Group")
        self.assertIn("Observed Hits", display.columns)
        self.assertIn("odds_ratio", display.columns)
        self.assertIn("fisher_pvalue", display.columns)
        self.assertEqual(display.loc[0, "Peak Group"], "Cluster 2")

class StreamlitAppSmokeTests(unittest.TestCase):
    def authenticated_app(self) -> AppTest:
        app = AppTest.from_file(PROJECT_ROOT / "app_v1.py", default_timeout=90)
        app.run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_application_opens_directly_without_login_gate(self):
        app = AppTest.from_file(PROJECT_ROOT / "app_v1.py", default_timeout=90)
        app.run()

        self.assertNotIn("Username", [item.label for item in app.text_input])
        self.assertNotIn("Password", [item.label for item in app.text_input])
        self.assertNotIn("Log in", [item.label for item in app.button])
        self.assertIn("Reference Enrichment", [item.label for item in app.button])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_bed_uploader_normalizes_numeric_chromosomes_and_warns(self):
        app = self.authenticated_app()
        next(button for button in app.button if button.label == "Reference Enrichment").click()
        app.run(timeout=90)

        next(
            item for item in app.file_uploader
            if item.label == "Upload BED/narrowPeak/broadPeak"
        ).set_value(("numeric.bed", b"1\t10\t20\tpeak_a\nchr2\t30\t40\tpeak_b\n", "text/plain"))
        app.run(timeout=90)

        stored = app.session_state["_peaksig_workflow_uploads"]["s_up_0"][0]
        self.assertEqual(
            stored["data"],
            b"chr1\t10\t20\tpeak_a\nchr2\t30\t40\tpeak_b\n",
        )
        self.assertEqual(stored["chromosome_prefix_added"], 1)
        self.assertTrue(
            any("added the `chr` prefix to 1 chromosome value" in item.value for item in app.warning)
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_plotly_download_helper_exports_only_after_prepare_click(self):
        app = AppTest.from_string(
            """
import streamlit as st
from types import SimpleNamespace
from peaksig.ui_shell import render_plotly_figure_downloads

class FakeFigure:
    layout = SimpleNamespace(annotations=[])
    data = []

    def to_plotly_json(self):
        return {"data": [], "layout": {}}

    def update_layout(self, **kwargs):
        pass

    def update_xaxes(self, **kwargs):
        pass

    def update_yaxes(self, **kwargs):
        pass

    def to_json(self):
        return '{"data": [], "layout": {}}'

    def to_image(self, **kwargs):
        st.session_state["export_calls"] = st.session_state.get("export_calls", 0) + 1
        st.session_state.setdefault("export_formats", []).append(kwargs.get("format"))
        return b"image-bytes"

st.session_state.setdefault("export_calls", 0)
render_plotly_figure_downloads(
    FakeFigure(),
    file_stem="test_figure",
    key_prefix="test_figure",
    width=900,
    height=500,
)
st.write(f"EXPORT_CALLS={st.session_state['export_calls']}")
"""
        )
        app.run()
        self.assertIn("EXPORT_CALLS=0", [item.value for item in app.markdown])
        self.assertEqual(len(app.get("download_button")), 0)

        prepare = next(item for item in app.button if item.label == "Prepare figure downloads")
        prepare.click().run()
        self.assertIn("EXPORT_CALLS=2", [item.value for item in app.markdown])
        self.assertEqual(
            app.session_state["export_formats"],
            ["svg", "png"],
        )
        self.assertEqual(len(app.get("download_button")), 2)
        self.assertTrue(
            all(
                item.key.startswith("_peaksig_transient_widget::")
                for item in app.get("download_button")
            )
        )

    def test_prepare_buttons_are_not_restored_as_workflow_state(self):
        from peaksig.ui_shell import _is_transient_widget_key

        self.assertTrue(_is_transient_widget_key("mb_binary_landscape_prepare"))
        self.assertTrue(_is_transient_widget_key("mb_focused_matrix_download"))
        self.assertTrue(
            _is_transient_widget_key(
                "_peaksig_transient_widget::mb_binary_landscape_prepare"
            )
        )

        app = AppTest.from_string(
            """
import streamlit as st
from peaksig.ui_shell import restore_workflow_state

st.session_state["_peaksig_workflow_states"] = {
    "multi_sample": {
        "mb_binary_landscape_prepare": False,
        "mb_focused_matrix_download": False,
        "mb_result_probe": {"rows": 12},
    }
}
st.session_state["_peaksig_workflow_restored_route"] = "pseudobulk"
restore_workflow_state("multi_sample")
st.write(f"HAS_PREPARE={'mb_binary_landscape_prepare' in st.session_state}")
st.write(f"HAS_DOWNLOAD={'mb_focused_matrix_download' in st.session_state}")
st.write(f"ROWS={st.session_state['mb_result_probe']['rows']}")
"""
        )
        app.run()
        self.assertIn("HAS_PREPARE=False", [item.value for item in app.markdown])
        self.assertIn("HAS_DOWNLOAD=False", [item.value for item in app.markdown])
        self.assertIn("ROWS=12", [item.value for item in app.markdown])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_light_compact_shell_and_example_label_are_configured(self):
        app_source = (PROJECT_ROOT / "app_v1.py").read_text(encoding="utf-8")
        shell_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        example_source = (PROJECT_ROOT / "peaksig" / "example_workflows.py").read_text(encoding="utf-8")
        theme_source = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertNotIn("render_login_gate", app_source)
        self.assertNotIn("render_logout_control", app_source)
        self.assertIn('st.image(str(PEAKSIG_LOGO), width=230)', shell_source)
        self.assertNotIn('st.logo(', shell_source)
        self.assertIn('height: 2.75rem !important', shell_source)
        self.assertIn('[data-testid="stSidebarUserContent"]', shell_source)
        self.assertNotIn("Local workspace · Human hg38", shell_source)
        self.assertNotIn("<div class=\"peaksig-command-bar\">", shell_source)
        self.assertIn('"Download example"', example_source)
        self.assertIn('base = "light"', theme_source)
        self.assertIn('toolbarMode = "minimal"', theme_source)
        self.assertIn('[data-testid="stAppDeployButton"]', shell_source)
        self.assertIn('[data-testid="stMainMenu"]', shell_source)
        self.assertIn('.stApp[data-test-script-state="running"]::after', shell_source)
        self.assertIn('content: "RUNNING…"', shell_source)

    def test_info_help_route_and_landing_license_are_available(self):
        app_source = (PROJECT_ROOT / "app_v1.py").read_text(encoding="utf-8")
        shell_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        info_source = (PROJECT_ROOT / "views" / "info_help.py").read_text(encoding="utf-8")
        landing_source = (PROJECT_ROOT / "views" / "landing.py").read_text(encoding="utf-8")

        self.assertIn('"info_help": render_info_help', app_source)
        self.assertIn('("info_help", "Info & Help")', shell_source)
        self.assertIn('with st.expander("Reference collections")', info_source)
        self.assertIn('with st.expander("Reproducibility & limitations")', info_source)
        self.assertIn('with st.expander("Troubleshooting & support")', info_source)
        self.assertIn("lorinc.pongor@hcemm.eu", info_source)
        self.assertIn("https://creativecommons.org/licenses/by-nc/4.0/", landing_source)

    def test_heatmap_group_gap_helper_only_marks_group_boundaries(self):
        figure = go.Figure()
        add_row_group_gaps(
            figure,
            [1, 1, 2, 2, 3],
            axis_pairs=((1, 1), (2, 2)),
        )
        self.assertEqual(len(figure.layout.shapes), 4)
        self.assertEqual(
            sorted({float(shape.y0) for shape in figure.layout.shapes}),
            [1.5, 3.5],
        )

    def test_binary_heatmap_labels_and_context_overlap_axis_are_plain_language(self):
        pattern_source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")
        for source in (pattern_source, context_source):
            self.assertIn('name="1 (yes)"', source)
            self.assertIn('name="0 (no)"', source)
            self.assertIn('legendgrouptitle_text="Overlap state"', source)
            self.assertNotIn('name="1 (Open)"', source)
            self.assertNotIn('name="0 (Closed)"', source)
        self.assertIn('title="Overlap %"', context_source)

    def test_tcga_expression_plot_has_grouped_boxes_and_cohort_separators(self):
        source = (PROJECT_ROOT / "views" / "tab9_tcga.py").read_text(encoding="utf-8")

        self.assertIn('fillcolor=fill_color', source)
        self.assertIn('width=0.22', source)
        self.assertIn('rgba(44,160,44,0.34)', source)
        self.assertIn('rgba(214,39,40,0.34)', source)
        self.assertIn('for boundary in np.arange(0.5, len(unique_cohorts) - 0.5, 1.0)', source)
        self.assertIn('color="rgba(71,85,105,0.30)"', source)
        self.assertIn('range=[-0.5, len(x_order) - 0.5]', source)
        self.assertIn('0 if expression_min >= 0 else expression_min', source)

    def test_tcga_clinical_plots_use_larger_consistent_typography(self):
        from views.tab9_tcga import _style_clinical_prognostic_figure

        figure = go.Figure(
            go.Scatter(x=[0, 1], y=[1, 0], mode="text", text=["4", "2"])
        )
        figure.add_annotation(x=0.5, y=0.5, text="HR = 2")
        _style_clinical_prognostic_figure(figure)

        self.assertEqual(figure.layout.title.font.size, 20)
        self.assertEqual(figure.layout.xaxis.tickfont.size, 16)
        self.assertEqual(figure.layout.yaxis.title.font.size, 18)
        self.assertEqual(figure.layout.annotations[0].font.size, 14)
        self.assertEqual(figure.data[0].textfont.size, 14)

    def test_tcga_expression_supports_cohort_filtering_and_significance_stars(self):
        from views.tab9_tcga import _pvalue_stars

        self.assertEqual(_pvalue_stars(0.06), "")
        self.assertEqual(_pvalue_stars(0.05), "*")
        self.assertEqual(_pvalue_stars(0.01), "**")
        self.assertEqual(_pvalue_stars(0.001), "***")
        self.assertEqual(_pvalue_stars(0.0001), "****")

        source = (PROJECT_ROOT / "views" / "tab9_tcga.py").read_text(encoding="utf-8")
        self.assertIn('"Tumor types to include"', source)
        self.assertIn("default=available_tcga_cohorts", source)
        self.assertIn("plot_signature = (search_gene, tuple(selected_tcga_cohorts))", source)
        self.assertIn("stars = _pvalue_stars(stat_row['Pval'])", source)
        self.assertIn("**Significance thresholds**", source)

    def test_streamlit_width_api_and_tcga_gene_state_are_unambiguous(self):
        python_sources = "\n".join(
            path.read_text(encoding="utf-8")
            for path in PROJECT_ROOT.rglob("*.py")
            if "__pycache__" not in path.parts and "tests" not in path.parts
        )
        tcga_source = (PROJECT_ROOT / "views" / "tab9_tcga.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("use_container_width", python_sources)
        self.assertIn('if "t9_gene_text_search" not in st.session_state:', tcga_source)
        self.assertNotIn(
            'value=st.session_state["t9_persistent_search_str"]',
            tcga_source,
        )

    def test_tcga_survival_section_links_to_survsig_below_run_button(self):
        source = (PROJECT_ROOT / "views" / "tab9_tcga.py").read_text(encoding="utf-8")

        button_position = source.index('run_km_analysis = st.button(')
        banner_position = source.index('For more detailed survival analysis options please visit SurvSig:')
        analysis_position = source.index('if run_km_analysis:')
        self.assertLess(button_position, banner_position)
        self.assertLess(banner_position, analysis_position)
        self.assertIn('https://survsig.hcemm.eu/', source)

    def test_focused_motif_overlay_can_scan_without_enrichment_test(self):
        app = AppTest.from_string(
            """
from views.motif_analysis import render_focused_motif_overlay

render_focused_motif_overlay(
    ["chr1:100-101", "chr1:200-201"],
    key_prefix="overlay_smoke",
)
""",
            default_timeout=90,
        )
        app.run(timeout=90)
        self.assertIn(
            "Scan all displayed loci for motif overlay",
            [item.label for item in app.button],
        )
        self.assertIn(
            "Motifs to add to the focused heatmap (select 1–10)",
            [item.label for item in app.multiselect],
        )
        self.assertNotIn("Run motif enrichment", [item.label for item in app.button])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        next(
            item for item in app.button
            if item.label == "Scan all displayed loci for motif overlay"
        ).click()
        app.run(timeout=90)
        self.assertIn(
            "Add motif results as a third heatmap",
            [item.label for item in app.checkbox],
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_supervised_workflow_keeps_only_direct_motif_overlay(self):
        source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")
        self.assertNotIn("Motif enrichment across supervised peak groups", source)
        self.assertNotIn("render_grouped_motif_enrichment", source)
        self.assertNotIn("Motif enrichment across discovered peak clusters", source)
        self.assertIn(
            'render_focused_motif_overlay(\n                                    list(ordered_super_loci_tuple), key_prefix="t8_s2_motif"',
            source,
        )

    def test_supervised_context_focused_heatmap_reuses_displayed_rows_and_short_labels(self):
        source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")

        self.assertIn('"t8_heatmap_min_overlaps": 1', source)
        self.assertIn('ordered_super_loci_tuple = tuple(ordered_super_loci_plot)', source)
        self.assertIn('focused_super_classes_s2 = list(ordered_super_classes_plot)', source)
        self.assertIn('main_mat_df=ordered_bin_s2_plot', source)
        self.assertIn('"Significant in Target": "Target"', source)
        self.assertIn('"Significant in Background": "BG"', source)
        self.assertIn('"Not Significant": "NS"', source)
        self.assertNotIn('with st.container(height=680):', source)
        self.assertIn('key="t8_super_heat_fig"', source)
        self.assertIn('SUPERVISED_TARGET_COLOR = "#C62828"', source)
        self.assertIn('SUPERVISED_BACKGROUND_COLOR = "#1D3557"', source)
        self.assertIn('(\"Target\", SUPERVISED_TARGET_COLOR)', source)
        self.assertIn('(\"Background\", SUPERVISED_BACKGROUND_COLOR)', source)
        self.assertNotIn('"#9CA3AF"', source)
        self.assertIn('row_groups=ordered_super_classes', source)
        self.assertIn('statistical_preview = statistical_records.head(1000)', source)
        self.assertNotIn('csv_spec_bytes = res_df.to_csv(index=False)', source)
        self.assertIn('with st.form("t8_s2_coloc_settings_form"', source)
        self.assertIn('"Update co-localization"', source)
        self.assertIn('cache_token=("supervised-landscape-v1", matrix_signature_s2)', source)
        self.assertIn('cache_token=("supervised-colocalization-v1", coloc_signature_s2)', source)
        self.assertIn('key_prefix="t8_supervised_statistics"', source)
        self.assertIn('"Performance — current co-localization query/cache retrieval: "', source)
        self.assertIn('figure_export_col_s2, class_export_col_s2, bed_export_col_s2 = st.columns(3)', source)
        self.assertIn('key_prefix="t8_supervised_group_beds"', source)
        self.assertIn('"Significant in Target",\n                                    "Significant in Background",\n                                    "Not Significant"', source)

        shell_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        self.assertNotIn("Figure files are generated only when requested.", shell_source)
        self.assertNotIn("The complete CSV is generated only when requested.", source)

    def test_context_driver_defaults_and_overlay_labels(self):
        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")
        motif_source = (PROJECT_ROOT / "views" / "motif_analysis.py").read_text(encoding="utf-8")
        self.assertEqual(context_source.count('default_database="Cistrome Tranfac"'), 2)
        self.assertIn('title="Track overlaps (%)"', context_source)
        self.assertIn("label_map.get(motif_id, motif_id)", motif_source)

    def test_workflow_shell_renders_without_legacy_tabs(self):
        app = self.authenticated_app()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertNotIn("Username", [item.label for item in app.text_input])
        self.assertNotIn("Log out", [item.label for item in app.button])
        self.assertEqual(len(app.tabs), 0)
        self.assertNotIn("Interface version", [item.label for item in app.radio])
        self.assertNotIn("Use hybrid workspace", [item.label for item in app.toggle])
        self.assertTrue(
            {
                "Workflow Guide",
                "Reference Enrichment",
                "Gene-Centric Enrichment",
                "Locus Explorer",
                "Pattern Enrichment",
                "[Pseudo]bulk Profiling",
                "Epigenetic Context Explorer",
                "Genome Build Conversion",
                "rsID to BED Conversion",
                "TCGA Expression Explorer",
                "Manual & tutorials",
            } <= {button.label for button in app.button}
        )

    def test_primary_query_pages_use_equal_bordered_input_and_database_panels(self):
        locus_source = (PROJECT_ROOT / "views" / "tab7_single_locus.py").read_text(encoding="utf-8")
        reference_source = (PROJECT_ROOT / "views" / "tab1_single.py").read_text(encoding="utf-8")
        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")

        self.assertIn("col1, col2 = st.columns(2)", locus_source)
        self.assertIn("input_col, database_col = st.columns(2, vertical_alignment=\"top\")", reference_source)
        self.assertIn("input_col, database_col = st.columns(2)", context_source)
        self.assertGreaterEqual(locus_source.count("st.container(border=True)"), 2)
        self.assertGreaterEqual(reference_source.count("st.container(border=True)"), 2)
        self.assertGreaterEqual(context_source.count("st.container(border=True)"), 2)

    def test_reference_actions_and_filters_are_grouped_with_their_panels(self):
        source = (PROJECT_ROOT / "views" / "tab1_single.py").read_text(encoding="utf-8")
        query_start = source.index("with input_col:")
        reference_start = source.index("with database_col:")
        reset_handler = source.index("# Reset handler")

        query_panel = source[query_start:reference_start]
        reference_panel = source[reference_start:reset_handler]
        self.assertIn('button("🚀 Run Analysis"', query_panel)
        self.assertIn('button("🗑 Clear / Reset All"', query_panel)
        self.assertIn("render_reference_filters(", reference_panel)

        helper_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        self.assertIn('"Filter: Min peaks in Database Track"', helper_source)
        self.assertIn('"Min samples per Factor/Label"', helper_source)

    def test_every_active_reference_collection_uses_shared_filters(self):
        for relative_path in (
            "views/tab1_single.py",
            "views/tab3_multi.py",
            "views/tab4_pseudobulk.py",
            "views/tab5_genefilter.py",
            "views/tab7_single_locus.py",
            "views/tab8_gwas.py",
        ):
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            self.assertIn("Reference collection", source, relative_path)
            self.assertIn("render_reference_filters(", source, relative_path)

    def test_matrix_annotation_and_display_sections_share_one_row(self):
        pattern_source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = (PROJECT_ROOT / "views" / "tab4_pseudobulk.py").read_text(encoding="utf-8")

        self.assertIn('st.expander("Sample labels & metadata (optional)"', pattern_source)
        self.assertIn("annotation_col_mb, sample_display_host_mb = st.columns", pattern_source)
        self.assertIn('st.expander("Sample labels & metadata (optional)"', pseudobulk_source)
        self.assertIn("annotation_col_pb, sample_display_host_pb = st.columns", pseudobulk_source)
        self.assertNotIn(
            "Display and annotation controls become available after",
            pattern_source + pseudobulk_source,
        )

    def test_matrix_display_controls_are_available_before_ingestion(self):
        app = self.authenticated_app()
        next(button for button in app.button if button.label == "Pattern Enrichment").click()
        app.run(timeout=90)
        sample_panel = next(panel for panel in app.expander if panel.label == "Sample labels & metadata (optional)")
        self.assertIn("Infer Cohort / Group from Filename", [item.label for item in sample_panel.checkbox])
        self.assertIn("Heatmap labels", [item.label for item in sample_panel.selectbox])
        self.assertIn("Sample metadata (CSV/TSV)", [item.label for item in sample_panel.file_uploader])
        self.assertFalse(any(item.value.startswith("Preview") for item in app.caption))

        long_name = "LUSC_" + "LongSampleIdentifier" * 5 + ".bed"
        app.session_state["_peaksig_workflow_uploads"]["mb_beds_in_0"] = [
            {"name": long_name, "data": b"chr1\t1\t10\n"},
            {"name": "LUAD_other.bed", "data": b"chr1\t2\t11\n"},
        ]
        app.selectbox(key="mb_label_mode_choice").select("Custom Delimited Positions")
        app.checkbox(key="mb_infer_cohort_check").check()
        app.run(timeout=90)
        captions = [item.value for item in app.caption]
        self.assertIn("Using 2 previously loaded files.", captions)
        preview = next(value for value in captions if value.startswith("Preview:"))
        self.assertIn("…", preview)
        self.assertIn("Group: `LUSC`", preview)
        self.assertNotIn(long_name, preview)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        next(button for button in app.button if button.label == "[Pseudo]bulk Profiling").click()
        app.run(timeout=90)
        sample_panel = next(panel for panel in app.expander if panel.label == "Sample labels & metadata (optional)")
        self.assertIn(
            "Infer cohort from column names",
            [item.label for item in sample_panel.checkbox],
        )
        self.assertIn("Heatmap labels", [item.label for item in sample_panel.selectbox])
        self.assertIn("Sample metadata (CSV/TSV)", [item.label for item in sample_panel.file_uploader])
        self.assertFalse(any(item.value.startswith("Preview") for item in app.caption))
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_pseudobulk_compact_settings_keep_column_based_labels_and_metadata(self):
        app = self.authenticated_app()
        app.button(key="workflow_nav_pseudobulk").click().run(timeout=90)
        long_label = "LUAD_" + "LongSampleIdentifier" * 5
        values = "".join(f"chr1:{i * 10 + 1}-{i * 10 + 10}\t{i:.1f}\t{i * 0.4:.2f}\n" for i in range(1, 17))
        content = f"Peak\t{long_label}\tLUSC_second\n{values}".encode()
        app.file_uploader(key="pb_pure_cont_in").set_value(("matrix.tsv", content, "text/tab-separated-values"))
        app.selectbox(key="pb_label_mode_choice").select("Custom Delimited Positions")
        app.checkbox(key="pb_infer_cohort_check").check()
        app.button(key="pb_step1_load_matrix_btn").click().run(timeout=90)
        self.assertEqual(list(app.session_state["pb_cont_mat"].columns), [long_label, "LUSC_second"])
        preview = next(item.value for item in app.caption if item.value.startswith("Preview:"))
        self.assertIn("…", preview)
        self.assertIn("Group: `LUAD`", preview)
        self.assertNotIn(long_label, preview)
        self.assertNotIn("matrix.tsv", preview)

        metadata = f"Sample,Cohort,Label\n{long_label},A,First\nLUSC_second,B,Second\n".encode()
        app.file_uploader(key="pb_meta_upload").set_value(("samples.csv", metadata, "text/csv"))
        app.button(key="pb_step1_load_matrix_btn").click().run(timeout=90)
        app.selectbox(key="pb_lbl_col_choice").select("Label").run(timeout=90)
        bindings = app.session_state["pb_custom_metadata"]
        self.assertEqual(bindings.loc[long_label, "Group"], "A")
        self.assertEqual(bindings.loc[long_label, "Display_Label"], "First")
        self.assertFalse(any(item.value.startswith("Preview") for item in app.caption))
        self.assertEqual(len(app.error), 0, [item.value for item in app.error])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_privacy_configuration(self):
        config_path = PROJECT_ROOT / ".streamlit" / "config.toml"
        with config_path.open("rb") as handle:
            config = tomllib.load(handle)
        self.assertIs(config["browser"]["gatherUsageStats"], False)
        self.assertIs(config["server"]["enableXsrfProtection"], True)
        self.assertEqual(config["server"]["disconnectedSessionTTL"], 300)
        shell_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        self.assertNotIn("render_cookie_banner", shell_source)

    def test_landing_description_and_privacy_notices(self):
        app = self.authenticated_app()
        landing_copy = [item.value for item in app.markdown]
        intro = next(i for i, value in enumerate(landing_copy) if "helps you interpret genomic regions" in value)
        guide = next(i for i, value in enumerate(landing_copy) if "Which PeakSig workflow should I use?" in value)
        self.assertLess(intro, guide)
        self.assertFalse(any("QUICK RULE" in value for value in landing_copy))
        self.assertTrue(
            any("one essential session cookie" in item.value for item in app.sidebar.caption)
        )

        next(button for button in app.sidebar.button if button.key == "workflow_nav_privacy").click()
        app.run()
        self.assertEqual(app.session_state["_peaksig_workflow_route"], "info_help")
        self.assertIn("PeakSig privacy & data retention", [item.value for item in app.subheader])
        self.assertTrue(
            any("`_streamlit_xsrf`" in item.value and "does not use tracking cookies" in item.value
                for item in app.markdown)
        )
        self.assertFalse(any("cookies-privacy-policy" in item.value for item in (*app.markdown, *app.caption)))
        self.assertTrue(
            any("within five minutes" in item.value and "Download any results" in item.value
                for item in app.markdown)
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_locus_usage_counts_only_analysis_attempts(self):
        from peaksig.usage_metrics import read_weekly_usage

        with tempfile.TemporaryDirectory() as private_dir:
            path = Path(private_dir) / "weekly.sqlite3"
            with patch.dict(os.environ, {"PEAKSIG_USAGE_DB": str(path)}):
                app = self.authenticated_app()
                next(button for button in app.sidebar.button if button.label == "Locus Explorer").click().run()
                self.assertFalse(path.exists())
                search = lambda: next(button for button in app.button if button.label == "🚀 Search Locus")

                app.text_input(key="sl_loc_input").set_value("invalid")
                search().click().run()
                self.assertFalse(path.exists())

                app.text_input(key="sl_loc_input").set_value("chr1:10-20")
                empty_result = pd.DataFrame(columns=["track_bins_total", "exact_overlap_query_peaks"])
                with patch("views.tab7_single_locus.run_peaksig", return_value=empty_result):
                    search().click().run()
                    app.run()  # A normal rerun must not count the previous search again.
                with patch("views.tab7_single_locus.run_peaksig", side_effect=RuntimeError("test failure")):
                    search().click().run()

                rows = read_weekly_usage()
                self.assertEqual({(row[1], row[2], row[-1]) for row in rows},
                                 {("single_locus", 0, 1), ("single_locus", 1, 1)})
                self.assertFalse(app.exception, [item.message for item in app.exception])

    def test_small_fix_controls_and_public_landing_message(self):
        shell_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        engine_source = (PROJECT_ROOT / "peaksig" / "engine.py").read_text(encoding="utf-8")
        config_source = (PROJECT_ROOT / "peaksig" / "config.py").read_text(encoding="utf-8")
        landing_source = (PROJECT_ROOT / "views" / "landing.py").read_text(encoding="utf-8")
        pattern_source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = (PROJECT_ROOT / "views" / "tab4_pseudobulk.py").read_text(encoding="utf-8")
        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")
        gene_source = (PROJECT_ROOT / "views" / "tab5_genefilter.py").read_text(encoding="utf-8")

        self.assertNotIn('st.popover("Export workspace"', shell_source)
        self.assertIn("free and open to all users", landing_source)
        self.assertIn(
            "Tutorials, input, figures tutorials and manuals can be found",
            landing_source,
        )
        self.assertIn('max_threads: int = min(8', config_source)
        self.assertIn('process_environment["RAYON_NUM_THREADS"]', engine_source)
        self.assertIn(
            'available_methods = ["K-Means (Default)", "Dynamic Tree Cut (DTC)"]',
            pattern_source,
        )
        self.assertIn(
            'available_methods = ["Dynamic Tree Cut (DTC)", "K-Means"]',
            pseudobulk_source,
        )
        self.assertIn(
            'available_methods = ["K-Means (Default)", "Dynamic Tree Cut (DTC)"]',
            context_source,
        )
        self.assertIn('"Maximum patterns to analyze"', pattern_source)
        self.assertIn("max_value=25_000", pattern_source)
        self.assertIn('max_variable_peaks = min(25000, len(mat))', pseudobulk_source)
        self.assertIn('"BED Generation"', gene_source)
        self.assertNotIn("BED Generation & Background Settings", gene_source)
        self.assertNotIn("Download Generated Background BED", gene_source)
        self.assertNotIn("Dynamic Multi-Level Enrichment Profile", pattern_source + pseudobulk_source + context_source + gene_source)
        self.assertNotIn("Focused Factor Co-localization Validation", pattern_source + pseudobulk_source + context_source)

    def test_runtime_notice_is_shared_across_initial_workflow_views(self):
        shell_source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        self.assertIn("Run time is affected by number of input peaks and database size", shell_source)
        self.assertIn("100k coordinates runs for ~15 seconds", shell_source)

        expected_guards = {
            "tab1_single.py": "if not st.session_state.get('tab1_executed'):",
            "tab3_multi.py": "if not st.session_state.get('mb_step1_done'):",
            "tab4_pseudobulk.py": "if not st.session_state.get('pb_step1_done'):",
            "tab8_gwas.py": 'if not st.session_state.get("t8_executed"):',
        }
        for filename, guard in expected_guards.items():
            with self.subTest(view=filename):
                source = (PROJECT_ROOT / "views" / filename).read_text(encoding="utf-8")
                self.assertIn(guard, source)
                self.assertIn("render_runtime_notice()", source)

    def test_pattern_workflows_always_enrich_every_discovered_group(self):
        pattern_source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = (PROJECT_ROOT / "views" / "tab4_pseudobulk.py").read_text(encoding="utf-8")
        self.assertNotIn("Enrichment Scope", pattern_source)
        self.assertNotIn("Select Specific Prototypes", pattern_source)
        self.assertNotIn("Enrichment Scope", pseudobulk_source)
        self.assertNotIn("Select Specific Clusters", pseudobulk_source)
        self.assertIn("target_prototypes = valid_prototypes", pattern_source)
        self.assertIn("target_clusters = valid_clusters", pseudobulk_source)

    def test_pattern_defaults_and_examples_use_requested_cluster_settings(self):
        source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        self.assertIn(
            'min_value=2, max_value=30, value=3, step=1,\n                        key="mb_kmeans_k"',
            source,
        )
        common_state = source[
            source.index("common_pattern_state = {"):
            source.index("example_one_col.button(")
        ]
        self.assertIn('"mb_kmeans_k": 2', common_state)
        self.assertIn('"mb_max_k": 6', common_state)
        self.assertIn('"mb_max_patterns": PATTERN_DEFAULT_MAX_PATTERNS', common_state)
        self.assertIn('"mb_min_k": 2', common_state)
        tf_state = source[source.index('args=("pattern_tf",)'):source.index('example_two_col.button(')]
        self.assertIn('**common_pattern_state,\n                    "mb_min_k": 3', tf_state)

    def test_pattern_heatmap_retains_loci_and_supports_custom_top_annotations(self):
        samples = ["A", "B", "C", "D"]
        rows = np.repeat([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]], [1200, 1100, 20], axis=0)
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "multi_sample"
        app.session_state["mb_step1_done"] = True
        app.session_state["mb_consensus_df"] = pd.DataFrame(
            rows, columns=samples, index=[f"chr1:{i}-{i+1}" for i in range(len(rows))]
        )
        app.session_state["mb_raw_meta_df"] = pd.DataFrame({
            "Sample": samples, "Cohort": ["X", "X", "Y", "Y"], "Stage": ["I", "II", "I", "II"],
        })
        app.run(timeout=90)
        self.assertEqual(app.number_input(key="mb_max_patterns").value, 20_000)
        app.selectbox(key="mb_clustering_method").set_value("Dynamic Tree Cut (DTC)").run(timeout=90)
        self.assertEqual(app.slider(key="mb_dtc_cut_slider_v5").value, 0.85)
        self.assertEqual(app.slider(key="mb_dtc_deepsplit_v2").value, 0)
        app.selectbox(key="mb_clustering_method").set_value("K-Means (Default)").run(timeout=90)
        app.multiselect(key="mb_top_annotation_fields").set_value(["Stage"])
        app.number_input(key="mb_max_patterns").set_value(2)
        app.button(key="mb_run_cluster_btn").click().run(timeout=90)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        assignments = app.session_state["mb_cluster_df"]
        self.assertEqual(len(assignments), len(rows))
        self.assertEqual(assignments["assignment"].value_counts().to_dict(), {"fitted": 2300, "weak match": 20})
        figure = app.session_state["mb_heatmap_fig"]
        self.assertTrue(any(trace.name == "II" and trace.legendgrouptitle.text == "Stage" for trace in figure.data))
        self.assertTrue(any(trace.legendgroup == "prototype-profile" for trace in figure.data))
        standalone_strips = [tuple(trace.x) for trace in figure.data if trace.type == "heatmap" and len(trace.x) == 1]
        self.assertEqual(standalone_strips, [("Cluster",)])
        profile_labels = [annotation for annotation in figure.layout.annotations if annotation.xref.endswith(" domain")]
        self.assertEqual([item.text for item in profile_labels], ["<b>P1</b>", "<b>P2</b>"])
        self.assertTrue(all(item.font.color == "#000000" for item in profile_labels))
        borders = [shape for shape in figure.layout.shapes if shape.type == "rect"]
        self.assertEqual(len(borders), 3)  # Group, custom Stage, and prototype summary.
        self.assertIsNotNone(app.session_state["_peaksig_static_heatmap::mb_primary_heatmap"]["png"])

    def test_packaged_pseudobulk_example_uses_requested_filter_and_tree_settings(self):
        source = (PROJECT_ROOT / "views" / "tab4_pseudobulk.py").read_text(encoding="utf-8")
        example_state = source[
            source.index('args=("pseudobulk_nsclc",)'):
            source.index('"clear_keys": (', source.index('args=("pseudobulk_nsclc",)'))
        ]
        self.assertIn('"pb_top_n_filt": 10000', example_state)
        self.assertIn('"pb_dtc_deepsplit": 0', example_state)

    def test_updated_workflow_defaults_and_compact_context_copy(self):
        gene_source = (PROJECT_ROOT / "views" / "tab5_genefilter.py").read_text(encoding="utf-8")
        pattern_source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = (PROJECT_ROOT / "views" / "tab4_pseudobulk.py").read_text(encoding="utf-8")
        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")

        self.assertNotIn("Min Shared Hits", gene_source)
        self.assertNotIn("Significance cutoff", gene_source)
        self.assertIn("min(100000, len(consensus_df))", pattern_source)
        self.assertIn("min(15000, max_variable_peaks)", pseudobulk_source)
        self.assertIn("co-localization profiles across tracks", context_source)
        self.assertIn("Annotation & Factor Filtering", context_source)
        self.assertNotIn("Why choose Section", context_source)

    def test_query_actions_are_grouped_inside_their_input_panels(self):
        gene_source = (PROJECT_ROOT / "views" / "tab5_genefilter.py").read_text(encoding="utf-8")
        gene_input_start = gene_source.index("with input_col:")
        gene_reference_start = gene_source.index("with reference_col:")
        gene_input_panel = gene_source[gene_input_start:gene_reference_start]
        self.assertIn('button(\n                    "🚀 Run Analysis"', gene_input_panel)
        self.assertIn('"🗑️ Reset"', gene_input_panel)
        self.assertIn('type="primary"', gene_input_panel)
        self.assertNotIn("🔨 Generate BEDs", gene_source)
        self.assertIn("if run_enrichment_t5 and generation_ready_t5:", gene_source)

        locus_source = (PROJECT_ROOT / "views" / "tab7_single_locus.py").read_text(encoding="utf-8")
        locus_query_start = locus_source.index("with col1:")
        locus_reference_start = locus_source.index("with col2:")
        self.assertIn("🚀 Search Locus", locus_source[locus_query_start:locus_reference_start])

        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")
        context_query_start = context_source.index("with input_col:")
        context_reference_start = context_source.index("with database_col:")
        context_query_panel = context_source[context_query_start:context_reference_start]
        self.assertIn('"Drop inactive loci"', context_query_panel)
        self.assertIn('"Track sparsity cutoff"', context_query_panel)
        self.assertIn('"🔨 Ingest & Build Matrix"', context_query_panel)
        self.assertIn('"🗑️ Reset All Analyses"', context_query_panel)

    def test_reference_selector_has_no_database_description_captions(self):
        app = AppTest.from_string(
            """
from peaksig.ui_databases import render_database_selector

render_database_selector(
    "Reference database",
    key="caption_free_database",
    database_config={
        "Example": {
            "context": "Mixed / general",
            "assay": "Histone modification",
            "reference_type": "Primary samples and cell lines",
        }
    },
)
"""
        )
        app.run()
        self.assertEqual(len(app.caption), 0)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_encode_specific_factor_defaults_grouping_to_broad_organ(self):
        app = AppTest.from_string(
            """
import pandas as pd
from peaksig.ui_grouping import render_factor_grouping_controls

render_factor_grouping_controls(
    pd.DataFrame({
        "Factor": ["H3K27ac", "H3K27ac", "H3K4me3"],
        "broad_organ": ["Lung", "Breast", "Lung"],
        "track_name": ["a", "b", "c"],
    }),
    key_prefix="encode_default_test",
    prefer_broad_organ=True,
)
"""
        )
        app.run()
        factor = next(item for item in app.selectbox if item.label == "Target Factor")
        factor.set_value("H3K27ac")
        app.run()
        grouping = next(item for item in app.selectbox if item.label == "Grouping Annotation")
        self.assertEqual(grouping.value, "broad_organ")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_cistrome_accessibility_defaults_to_atac_and_organ(self):
        app = AppTest.from_string(
            """
import pandas as pd
from peaksig.ui_grouping import render_factor_grouping_controls

render_factor_grouping_controls(
    pd.DataFrame({
        "Factor": ["ATAC", "ATAC", "ATAC"],
        "Organ": ["lung", "breast", "brain"],
        "broad_organ": ["Lung", "Breast", "Brain / CNS"],
        "track_name": ["a", "b", "c"],
    }),
    key_prefix="cistrome_accessibility_default_test",
    database_name="Cistrome Chromatin Accessibility",
)
"""
        )
        app.run()
        factor = next(item for item in app.selectbox if item.label == "Target Factor")
        grouping = next(item for item in app.selectbox if item.label == "Grouping Annotation")
        self.assertEqual(factor.value, "ATAC")
        self.assertEqual(grouping.value, "Organ")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_grouping_annotation_filter_subsets_only_displayed_rows(self):
        app = AppTest.from_string(
            """
import pandas as pd
import streamlit as st
from peaksig.ui_grouping import render_factor_grouping_controls

filtered, grouping = render_factor_grouping_controls(
    pd.DataFrame({
        "Factor": ["H3K27ac", "H3K27ac", "H3K27ac"],
        "broad_organ": ["Lung", "Breast", "Brain / CNS"],
        "giggle_score": [8.0, 5.0, 2.0],
        "track_name": ["a", "b", "c"],
    }),
    key_prefix="group_filter_test",
    prefer_broad_organ=True,
)
st.session_state["plot_grouping"] = grouping
st.session_state["displayed_organs"] = sorted(filtered["broad_organ"].astype(str).unique().tolist())
"""
        )
        app.run()
        factor = next(item for item in app.selectbox if item.label == "Target Factor")
        factor.set_value("H3K27ac")
        app.run()
        grouping = next(
            item for item in app.selectbox
            if item.label == "Grouping Annotation"
        )
        grouping.set_value("Factor")
        app.run()
        filter_annotation = next(
            item for item in app.selectbox
            if item.label == "Filter Grouping Annotation"
        )
        filter_annotation.set_value("broad_organ")
        app.run()
        categories = next(
            item for item in app.multiselect
            if item.label == "Filter categories to keep"
        )
        categories.set_value(["Lung"])
        app.run()
        self.assertEqual(app.session_state["plot_grouping"], "Factor")
        self.assertEqual(app.session_state["displayed_organs"], ["Lung"])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_completion_popups_and_requested_reference_copy_are_removed(self):
        sources = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (PROJECT_ROOT / "views").glob("*.py")
        )
        self.assertNotIn("Analysis Complete", sources)
        self.assertNotIn("Analysis complete", sources)
        self.assertNotIn("Successfully generated BEDs", sources)
        self.assertNotIn("Compare target and background gene regions", sources)
        self.assertNotIn("Overlap metric:", sources)

    def test_cell_line_reference_databases_appear_in_reference_selector(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "region_enrichment"
        app.run(timeout=90)
        database_selector = next(
            item for item in app.selectbox if item.label == "Reference database"
        )
        self.assertIn("NCI-60 (cell line)", database_selector.options)
        self.assertIn("SCLC (cell line)", database_selector.options)

    def test_reference_selector_filters_databases_by_biological_context(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "region_enrichment"
        app.run(timeout=90)
        context_selector = next(
            item for item in app.segmented_control if item.label == "Biological context"
        )
        context_selector.set_value("Cancer")
        app.run(timeout=90)

        database_selector = next(
            item for item in app.selectbox if item.label == "Reference database"
        )
        self.assertEqual(
            database_selector.options,
            ["TCGA ATAC", "NCI-60 (cell line)", "SCLC (cell line)"],
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_results_forward_interface_is_permanent_and_preserves_navigation(self):
        app = self.authenticated_app()
        self.assertNotIn("Use hybrid workspace", [item.label for item in app.toggle])

        next(button for button in app.button if button.label == "Epigenetic Context Explorer").click()
        app.run(timeout=90)
        self.assertEqual(app.session_state["_peaksig_workflow_route"], "gwas")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_hybrid_shell_uses_consistent_cross_browser_type_without_stage_boxes(self):
        source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        self.assertIn("font-size: 16px !important;", source)
        self.assertIn("-webkit-text-size-adjust: 100%;", source)
        self.assertIn("text-size-adjust: 100%;", source)
        self.assertNotIn("font-size: 20px !important;", source)
        self.assertNotIn("peaksig-stage-rail", source)

    def test_sidebar_uses_the_vector_logo_assets(self):
        source = (PROJECT_ROOT / "peaksig" / "ui_shell.py").read_text(encoding="utf-8")
        self.assertIn("st.logo(", source)
        self.assertNotIn('st.title("PeakSig")', source)
        self.assertIn('width: 11.5rem !important;', source)
        self.assertTrue((PROJECT_ROOT / "assets" / "branding" / "peaksig-logo-full.svg").is_file())
        self.assertTrue((PROJECT_ROOT / "assets" / "branding" / "peaksig-logo-mark.svg").is_file())

    def test_single_epigen_theme_has_white_background_and_no_picker(self):
        from peaksig.ui_shell import get_active_color_scheme

        app = self.authenticated_app()
        self.assertNotIn("Color scheme", [item.label for item in app.selectbox])
        self.assertEqual(get_active_color_scheme()["background"], "#FFFFFF")
        self.assertEqual(get_active_color_scheme()["input"], "#F0F2F6")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_boxplot_controls_are_compact_and_workflow_local(self):
        app = AppTest.from_string(
            """
from peaksig.ui_shell import render_boxplot_controls, render_minimum_boxplot_samples

render_minimum_boxplot_samples(key_prefix="first_boxplot")
render_boxplot_controls(key_prefix="first_boxplot")
render_minimum_boxplot_samples(key_prefix="second_boxplot")
render_boxplot_controls(key_prefix="second_boxplot")
"""
        )
        app.run()

        self.assertEqual([item.label for item in app.expander], ["🎨 Plot settings", "🎨 Plot settings"])
        extreme_values = [item for item in app.selectbox if item.label == "Extreme values"]
        self.assertEqual(len(extreme_values), 2)
        self.assertEqual([item.value for item in extreme_values], ["Include outliers", "Include outliers"])
        minimum_samples = [item for item in app.number_input if item.label == "Min samples per row"]
        self.assertEqual([item.value for item in minimum_samples], [3, 3])

        extreme_values[0].set_value("Hide outliers (1.5×IQR)")
        minimum_samples[0].set_value(5)
        app.run()
        extreme_values = [item for item in app.selectbox if item.label == "Extreme values"]
        self.assertEqual(extreme_values[0].value, "Hide outliers (1.5×IQR)")
        self.assertEqual(extreme_values[1].value, "Include outliers")
        minimum_samples = [item for item in app.number_input if item.label == "Min samples per row"]
        self.assertEqual([item.value for item in minimum_samples], [5, 3])

    def test_plotting_metric_is_a_shared_giggle_first_dropdown(self):
        app = AppTest.from_string(
            """
from peaksig.ui_shell import render_boxplot_controls

metric_label, metric_column = render_boxplot_controls(
    key_prefix="test_boxplot",
    metric_key="test_metric",
)
"""
        )
        app.run()

        metric = next(item for item in app.selectbox if item.label == "Select Plotting Metric")
        self.assertEqual(metric.options, ["GIGGLE Score", "Log2 Odds Ratio"])
        self.assertEqual(metric.value, "GIGGLE Score")
        self.assertNotIn("Select Plotting Metric", [item.label for item in app.radio])

        metric.set_value("Log2 Odds Ratio")
        app.run()
        metric = next(item for item in app.selectbox if item.label == "Select Plotting Metric")
        self.assertEqual(metric.value, "Log2 Odds Ratio")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_gene_centric_results_default_to_giggle_and_render_table_after_plot(self):
        app = AppTest.from_string(
            """
import pandas as pd
import streamlit as st
from views.tab5_genefilter import render_tab5

st.session_state["download_archive"] = {
    "tab4": {"table": None, "plot": None},
    "tab5": {"table": None, "plot": None},
}
st.session_state["tab5_executed"] = True
st.session_state["t5_active_db"] = "ENCODE Histone"
st.session_state["t5_run_time"] = 1.25
st.session_state["n_total_a_t5"] = 25
st.session_state["n_total_b_t5"] = 1000
st.session_state["t5_res"] = pd.DataFrame({
    "track_id": [1, 2, 3, 4, 5, 6],
    "track_name": [f"track_{index}" for index in range(1, 7)],
    "Factor": ["H3K27ac", "H3K27ac", "H3K27ac", "H3K4me3", "H3K4me3", "H3K4me3"],
    "broad_organ": ["Lung", "Lung", "Breast", "Lung", "Breast", "Breast"],
    "classification": ["cell line", "tissue", "cell line", "tissue", "cell line", "tissue"],
    "cancer": ["yes", "no", "yes", "no", "yes", "no"],
    "giggle_score": [120.0, 105.0, 95.0, 80.0, 70.0, 60.0],
    "a_hit": [15, 14, 13, 12, 11, 10],
    "b_hit": [100, 95, 90, 85, 80, 75],
    "Density_A (%)": [60.0, 56.0, 52.0, 48.0, 44.0, 40.0],
    "Density_B (%)": [10.0, 9.5, 9.0, 8.5, 8.0, 7.5],
    "OR": [13.5, 12.0, 11.0, 10.0, 9.0, 8.0],
    "Log2OR": [2.58, 2.56, 2.53, 2.50, 2.46, 2.42],
    "Pval": [0.001, 0.002, 0.003, 0.004, 0.005, 0.006],
    "FDR_qval": [0.006, 0.006, 0.006, 0.006, 0.006, 0.006],
})

render_tab5(st.container(), show_header=False)
""",
            default_timeout=90,
        )
        app.run(timeout=90)

        metric = next(item for item in app.selectbox if item.label == "Select Plotting Metric")
        self.assertEqual(metric.value, "GIGGLE Score")
        self.assertIn("Top Factors/Groups", [item.label for item in app.number_input])
        self.assertGreaterEqual(len(app.get("plotly_chart")), 1)
        self.assertGreaterEqual(len(app.dataframe), 1)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        metric.set_value("Log2 Odds Ratio")
        app.run(timeout=90)
        self.assertEqual(
            next(item for item in app.selectbox if item.label == "Select Plotting Metric").value,
            "Log2 Odds Ratio",
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        source = (PROJECT_ROOT / "views" / "tab5_genefilter.py").read_text(encoding="utf-8")
        self.assertLess(
            source.index('key="t5_global_enrichment_plot"'),
            source.index('f"📋 Enrichment Statistics (Total Target:'),
        )

    def test_routes_to_one_workflow_at_a_time(self):
        app = self.authenticated_app()
        next(button for button in app.button if button.label == "Epigenetic Context Explorer").click()
        app.run(timeout=90)

        self.assertEqual(app.session_state["_peaksig_workflow_route"], "gwas")
        uploader_labels = {uploader.label for uploader in app.file_uploader}
        self.assertIn("Upload BED/narrowPeak/broadPeak/VCF (hg38):", uploader_labels)
        self.assertNotIn("Upload BED/narrowPeak/broadPeak", uploader_labels)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_epigenetic_context_accepts_uploaded_or_pasted_dbsnp_ids(self):
        lookup = PROJECT_ROOT / "databases" / "All_20180418.rsid_coordinates.parquet"
        self.assertTrue(lookup.is_file())
        resolved = rsids_to_bed("rs775809821", lookup)
        self.assertEqual(
            resolved.bed_bytes,
            b"chr1\t9993\t10045\trs775809821\n",
        )

        app = self.authenticated_app()
        next(button for button in app.button if button.label == "Epigenetic Context Explorer").click()
        app.run(timeout=90)
        input_type = next(item for item in app.radio if item.label == "Query input type")
        self.assertEqual(input_type.value, "Genomic coordinate file")
        input_type.set_value("dbSNP rsIDs")
        app.run(timeout=90)

        self.assertIn("Upload dbSNP rsID list", [item.label for item in app.file_uploader])
        self.assertIn("Or paste dbSNP rsIDs", [item.label for item in app.text_area])
        number_inputs = {item.label: item.value for item in app.number_input}
        self.assertEqual(number_inputs["Upstream of start (bp)"], 25)
        self.assertEqual(number_inputs["Downstream of end (bp)"], 25)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_all_workflow_routes_render(self):
        app = self.authenticated_app()
        for route_key in (
            "home",
            "region_enrichment",
            "gene_centric",
            "single_locus",
            "multi_sample",
            "pseudobulk",
            "gwas",
            "liftover",
            "rsid_converter",
            "tcga",
            "manual",
        ):
            app.session_state["_peaksig_workflow_route"] = route_key
            app.run(timeout=90)
            self.assertEqual(
                len(app.exception),
                0,
                f"{route_key}: {[item.message for item in app.exception]}",
            )

    def test_workflow_guide_is_the_default_landing_page_without_redundant_buttons(self):
        app = self.authenticated_app()
        self.assertEqual(app.session_state["_peaksig_workflow_route"], "home")
        self.assertTrue(
            (PROJECT_ROOT / "assets" / "landing" / "peaksig-workflow-guide.svg").is_file()
        )
        self.assertFalse(
            any(button.label.startswith("Open ") for button in app.button)
        )

        app.session_state["_peaksig_workflow_states"] = {
            "home": {"landing_analysis_region_enrichment": False}
        }
        app.session_state["_peaksig_workflow_restored_route"] = "region_enrichment"
        app.run(timeout=90)
        self.assertNotIn("home", app.session_state["_peaksig_workflow_states"])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        next(button for button in app.button if button.label == "Reference Enrichment").click()
        app.run(timeout=90)
        self.assertEqual(app.session_state["_peaksig_workflow_route"], "region_enrichment")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_packaged_example_registry_matches_supplied_inputs(self):
        from io import BytesIO
        from zipfile import ZipFile

        from peaksig.example_workflows import (
            EXAMPLES,
            example_download_payload,
            example_paths,
            example_sample_metadata_path,
            example_text,
        )

        self.assertEqual(
            set(EXAMPLES),
            {
                "reference_sclc",
                "gene_ne50",
                "locus_ascl1",
                "pattern_tf",
                "pattern_histone",
                "pseudobulk_nsclc",
                "context_prostate",
                "context_prostate_rsids",
            },
        )
        self.assertEqual(
            [path.name for path in example_paths("reference_sclc")],
            ["ASCL1_H2K27ac_SCLC_s.bed"],
        )
        self.assertEqual(
            EXAMPLES["reference_sclc"].aim,
            "Identify transcription factors enriched in active enhancers from ASCL1-positive "
            "small-cell lung cancer subtypes.",
        )
        self.assertEqual(
            EXAMPLES["reference_sclc"].input_summary,
            "One SCLC H3K27ac enhancer BED file.",
        )
        pattern_paths = example_paths("pattern_tf")
        self.assertEqual(len(pattern_paths), 10)
        self.assertEqual(pattern_paths, example_paths("pattern_histone"))
        self.assertTrue(all(path.parent.name == "tcga_atac_replicate_consensus_expand501" for path in pattern_paths))
        pattern_meta_path = example_sample_metadata_path("pattern_tf")
        self.assertEqual(pattern_meta_path, example_sample_metadata_path("pattern_histone"))
        pattern_metadata = pd.read_csv(pattern_meta_path)
        self.assertEqual(pattern_metadata["Sample_ID"].tolist(), [path.stem for path in pattern_paths])
        self.assertEqual(pattern_metadata["Cohort"].value_counts().to_dict(), {"LUAD": 5, "LUSC": 5})
        self.assertTrue(pattern_metadata["Display_Label"].is_unique)
        self.assertTrue(pattern_metadata["Source_Track"].str.endswith("_replicate_consensus_expanded501").all())
        prostate_bed, = example_paths("context_prostate")
        prostate_data, prostate_name, prostate_mime = example_download_payload("context_prostate")
        self.assertEqual(prostate_name, "Prostate_cancer_risk_loci_nat_gen_2023.bed")
        self.assertEqual(prostate_data, prostate_bed.read_bytes())
        self.assertEqual(prostate_mime, "text/plain")
        self.assertEqual(len(prostate_data.splitlines()), 451)
        self.assertEqual(
            len(parse_rsid_text(example_text("context_prostate_rsids"))),
            451,
        )
        for example_id in EXAMPLES:
            self.assertTrue(all(path.is_file() for path in example_paths(example_id)))

        single_data, single_name, single_mime = example_download_payload("gene_ne50")
        self.assertEqual(single_name, "NE_genes_from_NE50.txt")
        self.assertTrue(single_data.startswith(b"BEX1"))
        self.assertTrue(single_mime.startswith("text/"))

        archive_data, archive_name, archive_mime = example_download_payload("pattern_tf")
        self.assertEqual(archive_name, "peaksig_pattern_tf_example.zip")
        self.assertEqual(archive_mime, "application/zip")
        with ZipFile(BytesIO(archive_data)) as archive:
            self.assertEqual(archive.namelist(), [path.name for path in pattern_paths] + [pattern_meta_path.name])
            self.assertEqual(archive.read(pattern_meta_path.name), pattern_meta_path.read_bytes())

    def test_reference_colocalization_ranking_bed_parsing_and_row_groups(self):
        from io import BytesIO
        from zipfile import ZipFile

        from views.reference_colocalization import (
            _cluster_bed_archive,
            _co_localization_figure,
            _cluster_rows,
            _normalise_bed_coordinates,
            _rank_factor_labels,
        )

        ranking_frame = pd.DataFrame(
            {
                "track_name": ["a", "b", "c", "d", "e", "f"],
                "Factor": ["AR", "AR", "FOXA1", "NKX2-1", "TP63", "SOX2"],
                "giggle_score": [10.0, 30.0, 15.0, 50.0, 40.0, 20.0],
            }
        )
        ranked, label_column = _rank_factor_labels(ranking_frame, "giggle_score")
        self.assertEqual(label_column, "Factor")
        self.assertEqual(ranked[:5], ["NKX2-1", "TP63", "AR", "SOX2", "FOXA1"])

        loci, normalized = _normalise_bed_coordinates(
            b"chr1\t10\t20\tfirst\nchr1\t10\t20\tduplicate\nchr2\t30\t50\n"
        )
        self.assertEqual(loci, ["chr1:10-20", "chr2:30-50"])
        self.assertEqual(normalized, b"chr1\t10\t20\nchr2\t30\t50\n")

        matrix = pd.DataFrame(
            {
                "AR": [100, 100, 90, 0, 0, 10],
                "FOXA1": [90, 100, 80, 0, 10, 0],
                "TP63": [0, 0, 10, 100, 90, 100],
            },
            index=[f"chr1:{index}-{index + 1}" for index in range(6)],
        )
        labels, order = _cluster_rows(matrix, "K-Means", k=2, seed=42)
        self.assertEqual(set(labels), {1, 2})
        self.assertEqual(sorted(order.tolist()), list(range(6)))
        group_means = [
            matrix.to_numpy()[labels == label].mean()
            for label in sorted(set(labels))
        ]
        self.assertEqual(group_means, sorted(group_means, reverse=True))
        dtc_labels, dtc_order = _cluster_rows(
            matrix,
            "Dynamic Tree Cut (DTC)",
            cut_height=0.4,
            min_group_size=2,
        )
        self.assertGreaterEqual(len(set(dtc_labels)), 2)
        self.assertEqual(sorted(dtc_order.tolist()), list(range(6)))
        dtc_group_means = [
            matrix.to_numpy()[dtc_labels == label].mean()
            for label in sorted(set(dtc_labels))
        ]
        self.assertEqual(dtc_group_means, sorted(dtc_group_means, reverse=True))

        figure = _co_localization_figure(matrix, labels, "K-Means")
        cluster_trace, matrix_trace = figure.data[:2]
        self.assertEqual(cluster_trace.customdata[0][0][1], "chr1:0-1")
        self.assertIn("Coordinate", cluster_trace.hovertemplate)
        self.assertEqual(matrix_trace.customdata[2][1], "chr1:2-3")
        self.assertIn("Coordinate", matrix_trace.hovertemplate)
        self.assertEqual(figure.layout.yaxis2.matches, "y")

        archive_data = _cluster_bed_archive(matrix, labels)
        with ZipFile(BytesIO(archive_data)) as archive:
            self.assertEqual(
                archive.namelist(),
                ["cluster_1_loci.bed", "cluster_2_loci.bed"],
            )
            exported_coordinates = "".join(
                archive.read(name).decode("utf-8") for name in archive.namelist()
            )
        self.assertIn("chr1\t0\t1", exported_coordinates)
        self.assertIn("chr1\t5\t6", exported_coordinates)

    def test_colocalization_annotation_scope_groups_tracks_or_percentages(self):
        from peaksig.colocalization_scope import (
            ANNOTATION_OVERLAP,
            INDIVIDUAL_TRACKS,
            aggregate_matrix_by_annotation,
            apply_factor_annotation_scope,
            clean_track_name,
            normalize_enrichment_filter,
            prepare_grouped_factor_matrix,
        )

        self.assertEqual(clean_track_name("GSM2842766_sort_peaks.narrowPeak"), "GSM2842766")
        self.assertEqual(clean_track_name("GSM2842766"), "GSM2842766")

        metadata = pd.DataFrame(
            {
                "track_name": ["track_lung_2.bed", "track_breast.bed", "track_lung_1.bed"],
                "Factor": ["H3K27ac", "H3K27ac", "H3K27ac"],
                "broad_organ": ["Lung", "Breast", "Lung"],
            }
        )
        matrix = pd.DataFrame(
            {
                "track_lung_2.bed": [1, 0],
                "track_breast.bed": [0, 1],
                "track_lung_1.bed": [1, 1],
            },
            index=["chr1:1-10", "chr1:20-30"],
        )
        scope = normalize_enrichment_filter(
            {"filter_group_column": "broad_organ", "selected_filter_values": ["Lung"]}
        )
        self.assertEqual(scope, {"column": "broad_organ", "values": ["Lung"]})
        lung_only = apply_factor_annotation_scope(
            metadata,
            {"annotation_column": "broad_organ", "categories": ["Lung"]},
        )
        self.assertEqual(set(lung_only["broad_organ"]), {"Lung"})

        individual, labels, is_percent = prepare_grouped_factor_matrix(
            matrix,
            metadata,
            annotation_column="broad_organ",
            display=INDIVIDUAL_TRACKS,
        )
        self.assertFalse(is_percent)
        self.assertEqual(individual.attrs["column_groups"], ["Breast", "Lung", "Lung"])
        self.assertEqual(labels, list(individual.columns))
        self.assertEqual(set(np.unique(individual.to_numpy())), {0.0, 100.0})
        category_summary = aggregate_matrix_by_annotation(individual)
        self.assertEqual(list(category_summary.columns), ["Breast", "Lung"])
        self.assertEqual(category_summary.loc["chr1:1-10", "Breast"], 0.0)
        self.assertEqual(category_summary.loc["chr1:1-10", "Lung"], 100.0)
        self.assertEqual(category_summary.loc["chr1:20-30", "Breast"], 100.0)
        self.assertEqual(category_summary.loc["chr1:20-30", "Lung"], 50.0)

        aggregated, labels, is_percent = prepare_grouped_factor_matrix(
            matrix,
            metadata,
            annotation_column="broad_organ",
            display=ANNOTATION_OVERLAP,
        )
        self.assertTrue(is_percent)
        self.assertEqual(labels, ["Breast", "Lung"])
        self.assertEqual(aggregated.loc["chr1:1-10", "Lung"], 100.0)
        self.assertEqual(aggregated.loc["chr1:20-30", "Lung"], 50.0)

    def test_colocalization_annotation_scope_switches_to_single_factor_controls(self):
        app = AppTest.from_string(
            """
import pandas as pd
from peaksig.colocalization_scope import render_factor_annotation_scope

frame = pd.DataFrame({
    "track_name": ["a", "b", "c"],
    "Factor": ["AR", "AR", "FOXA1"],
    "broad_organ": ["Prostate", "Liver", "Prostate"],
    "classification": ["cell line", "tissue", "tissue"],
})
render_factor_annotation_scope(
    frame,
    key_prefix="scope_test",
    enrichment_filter={"column": "broad_organ", "values": ["Prostate"]},
)
            """
        )
        app.run(timeout=30)
        scope = next(
            item for item in app.selectbox
            if item.label == "Factor group annotation scope"
        )
        self.assertEqual(scope.value, "Match enrichment grouping filter")
        scope.select("Group one factor by annotation")
        app.run(timeout=30)
        self.assertIn("Filter Grouping Annotation", [item.label for item in app.selectbox])
        self.assertIn("Annotation heatmap display", [item.label for item in app.selectbox])
        display = next(
            item for item in app.selectbox
            if item.label == "Annotation heatmap display"
        )
        self.assertEqual(display.options, ["Annotation overlap (%)"])
        self.assertEqual(display.value, "Annotation overlap (%)")
        self.assertIn("Filter categories to keep", [item.label for item in app.multiselect])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_reference_enrichment_places_colocalization_before_raw_table(self):
        source = (PROJECT_ROOT / "views" / "tab1_single.py").read_text(encoding="utf-8")
        self.assertIn("render_reference_colocalization", source)
        self.assertLess(
            source.index("render_reference_colocalization("),
            source.index('st.subheader(f"📋 Raw Global Enrichment Results: {fname}")'),
        )
        coloc_source = (
            PROJECT_ROOT / "views" / "reference_colocalization.py"
        ).read_text(encoding="utf-8")
        self.assertIn('ranked_factors[:5]', coloc_source)
        self.assertIn('"K-Means"', coloc_source)
        self.assertIn('"Dynamic Tree Cut (DTC)"', coloc_source)
        self.assertIn('"🧬 Run co-localization analysis"', coloc_source)

    def test_reference_colocalization_filters_zero_overlap_by_default_and_can_keep_all_loci(self):
        from views import reference_colocalization as coloc

        retained, total = 15_000, 20_017
        app = AppTest.from_string(f"""
import pandas as pd
from views.reference_colocalization import render_reference_colocalization

bed = ''.join(f'chr1\\t{{i}}\\t{{i + 1}}\\n' for i in range({total})).encode()
render_reference_colocalization(
    key_prefix='test_coloc', current_input='test.bed', input_files={{'test.bed': bed}},
    enrichment_results={{'test.bed': pd.DataFrame({{
        'track_name': ['track-a'], 'Factor': ['AR'], 'giggle_score': [1.0],
    }})}}, active_database='Test DB', metric_column='giggle_score',
)
""")
        counts = []

        def fake_matrix(_, bed, *_args):
            loci, _ = coloc._normalise_bed_coordinates(bed)
            counts.append(len(loci))
            return pd.DataFrame({"track-a": np.arange(len(loci)) < retained}, index=loci), ("AR",)

        with patch.object(coloc, "db_config", {"Test DB": {"path": "unused"}}), patch.object(
            coloc, "_selected_track_matrix", side_effect=fake_matrix,
        ):
            app.run(timeout=30)
            self.assertNotIn("Maximum loci in heatmap", [item.label for item in app.number_input])
            self.assertTrue(app.checkbox(key="test_coloc_exclude_zero_overlap").value)
            app.selectbox(key="test_coloc_method").select("Pattern ordering (no groups)").run(timeout=30)
            app.button(key="test_coloc_run_btn").click().run(timeout=30)
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            result = app.session_state["test_coloc_result"]
            self.assertEqual(len(result["matrix"]), retained)
            self.assertEqual(counts, [total])
            self.assertNotIn("static_heatmap", result)
            self.assertEqual(len(app.get("plotly_chart")), 2)
            self.assertIn("Excluded 5,017 loci with zero overlap", " ".join(item.value for item in app.caption))

            app.checkbox(key="test_coloc_exclude_zero_overlap").uncheck()
            app.button(key="test_coloc_run_btn").click().run(timeout=30)
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            result = app.session_state["test_coloc_result"]
            self.assertEqual(len(result["matrix"]), total)
            self.assertTrue(result["static_heatmap"][0].startswith(b"\x89PNG"))
            self.assertEqual(len(app.get("plotly_chart")), 1)  # Only the summary stays interactive.

    def test_reference_colocalization_tree_fit_is_bounded_but_assigns_all_loci(self):
        from views import reference_colocalization as coloc

        matrix = pd.DataFrame({"AR": [0, 0, 2, 1, 0, 100, 98, 99, 100, 100]})
        with patch.object(coloc, "REFERENCE_COLOC_DTC_FIT_LIMIT", 4), patch.object(
            coloc, "linkage", wraps=coloc.linkage,
        ) as tree:
            labels, order = coloc._cluster_rows(matrix, "Dynamic Tree Cut (DTC)", min_group_size=1)
        self.assertEqual(len(tree.call_args.args[0]), 4)
        self.assertEqual(sorted(order.tolist()), list(range(len(matrix))))
        np.testing.assert_array_equal(labels, [2] * 5 + [1] * 5)
        self.assertFalse(coloc._use_static_colocalization_heatmap(pd.DataFrame(np.zeros((15_000, 1)))))
        self.assertTrue(coloc._use_static_colocalization_heatmap(pd.DataFrame(np.zeros((15_001, 1)))))
        self.assertTrue(coloc._use_static_colocalization_heatmap(pd.DataFrame(np.zeros((10_000, 101)))))

    def test_heatmap_revision_defaults_and_factor_group_summary(self):
        from views.tab8_gwas import generate_factor_overlap_by_group
        from views.reference_colocalization import (
            _co_localization_figure,
            _factor_overlap_summary_figure,
        )

        factor_tracks = pd.DataFrame(
            {
                "AR_track_1": [1, 1, 0, 0],
                "AR_track_2": [1, 0, 0, 0],
                "TP63_track_1": [0, 0, 1, 1],
            },
            index=["l1", "l2", "l3", "l4"],
        )
        colors = [[0.0, "#E41A1C"], [0.5, "#E41A1C"], [0.5, "#377EB8"], [1.0, "#377EB8"]]
        figure = generate_factor_overlap_by_group(
            tf_sub_mat=factor_tracks,
            tf_col_factors=["AR", "AR", "TP63"],
            selected_factors=["AR", "TP63"],
            row_groups=[0, 0, 1, 1],
            row_color_map=colors,
            group_centers=[{"text": "Prototype 1"}, {"text": "Prototype 2"}],
            group_title="Prototype",
        )
        self.assertEqual([trace.name for trace in figure.data], ["Prototype 1", "Prototype 2"])
        self.assertEqual(list(figure.data[0].x), [100.0, 0.0])
        self.assertEqual(list(figure.data[1].x), [0.0, 100.0])
        self.assertEqual(figure.data[0].marker.color, "#E41A1C")
        self.assertEqual(figure.data[1].marker.color, "#377EB8")

        reference_summary = _factor_overlap_summary_figure(
            pd.DataFrame(
                {"AR": [100.0, 50.0, 0.0, 0.0], "TP63": [0.0, 0.0, 100.0, 50.0]},
                index=["l1", "l2", "l3", "l4"],
            ),
            np.array([1, 1, 2, 2]),
            "K-Means",
        )
        self.assertEqual([trace.name for trace in reference_summary.data], ["Cluster 1", "Cluster 2"])
        self.assertEqual(list(reference_summary.data[0].x), [100.0, 0.0])
        self.assertEqual(list(reference_summary.data[1].x), [0.0, 100.0])

        grouped_matrix = pd.DataFrame(
            {
                "Breast | track_a": [0.0, 100.0, 0.0, 100.0],
                "Lung | track_b": [100.0, 100.0, 0.0, 0.0],
                "Lung | track_c": [100.0, 0.0, 0.0, 100.0],
            },
            index=["l1", "l2", "l3", "l4"],
        )
        grouped_matrix.attrs["column_groups"] = ["Breast", "Lung", "Lung"]
        grouped_matrix.attrs["preaggregated_percent"] = False
        grouped_heatmap = _co_localization_figure(
            grouped_matrix,
            np.array([1, 1, 2, 2]),
            "K-Means",
        )
        annotation_traces = [
            trace for trace in grouped_heatmap.data
            if list(trace.y) == ["Annotation"]
        ]
        self.assertEqual(len(annotation_traces), 1)
        self.assertFalse(grouped_heatmap.layout.xaxis3.showline)
        self.assertFalse(grouped_heatmap.layout.yaxis3.showline)
        self.assertEqual(grouped_heatmap.layout.yaxis4.matches, "y3")
        self.assertEqual(
            [trace.name for trace in grouped_heatmap.data if trace.showlegend],
            ["Breast", "Lung"],
        )
        first_legend_trace = next(
            index for index, trace in enumerate(grouped_heatmap.data) if trace.showlegend
        )
        last_heatmap_trace = max(
            index for index, trace in enumerate(grouped_heatmap.data) if trace.type == "heatmap"
        )
        self.assertGreater(first_legend_trace, last_heatmap_trace)
        self.assertEqual(grouped_heatmap.layout.margin.t, 20)

        annotation_overlap_matrix = pd.DataFrame(
            {"Breast": [0.0, 100.0], "Lung": [100.0, 50.0]},
            index=["l1", "l2"],
        )
        annotation_overlap_matrix.attrs["column_groups"] = ["Breast", "Lung"]
        annotation_overlap_matrix.attrs["preaggregated_percent"] = True
        annotation_overlap_heatmap = _co_localization_figure(
            annotation_overlap_matrix,
            np.array([1, 2]),
            "K-Means",
        )
        self.assertEqual(annotation_overlap_heatmap.layout.xaxis4.tickfont.size, 16)
        self.assertFalse(any(trace.showlegend for trace in annotation_overlap_heatmap.data))

        self.assertEqual(grouped_heatmap.layout.xaxis4.tickfont.size, 16)
        self.assertLess(grouped_heatmap.layout.legend.y, -0.4)

        self.assertEqual(
            top_annotation_colors(4),
            ["#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072"],
        )
        self.assertTrue(
            set(top_annotation_colors(4)).isdisjoint(
                {"#E41A1C", "#377EB8", "#4DAF4A", "#984EA3"}
            )
        )

        grouped_summary = _factor_overlap_summary_figure(
            pd.DataFrame(
                {"Breast": [0.0, 100.0, 0.0, 100.0], "Lung": [100.0, 50.0, 0.0, 50.0]}
            ),
            np.array([1, 1, 2, 2]),
            "K-Means",
            values_are_percent=True,
        )
        self.assertEqual(list(grouped_summary.data[0].y), ["Breast", "Lung"])
        self.assertEqual(list(grouped_summary.data[0].x), [50.0, 75.0])
        self.assertEqual(list(grouped_summary.data[1].x), [50.0, 25.0])
        self.assertEqual(grouped_summary.layout.legend.font.size, 14)

        pattern_source = (PROJECT_ROOT / "views" / "tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = (PROJECT_ROOT / "views" / "tab4_pseudobulk.py").read_text(encoding="utf-8")
        context_source = (PROJECT_ROOT / "views" / "tab8_gwas.py").read_text(encoding="utf-8")
        focused_source = (PROJECT_ROOT / "views" / "focused_validation.py").read_text(encoding="utf-8")
        reference_coloc_source = (
            PROJECT_ROOT / "views" / "reference_colocalization.py"
        ).read_text(encoding="utf-8")
        grouping_source = (
            PROJECT_ROOT / "peaksig" / "ui_grouping.py"
        ).read_text(encoding="utf-8")

        self.assertNotIn("Prototype Detailed Enrichment Records", pattern_source)
        self.assertNotIn("Cluster Detailed Enrichment Records", pseudobulk_source)
        self.assertNotIn("🔨 Apply Filters", pseudobulk_source)
        self.assertIn('min_value=2, max_value=30, value=3, step=1', pattern_source)
        self.assertIn('number_input("Number of Clusters (k)", 2, 50, 3, 1', pseudobulk_source)
        self.assertIn('select_all=False', focused_source)
        self.assertIn('generate_factor_overlap_by_group', focused_source)
        self.assertIn('_factor_overlap_summary_figure', reference_coloc_source)
        self.assertIn('st.markdown("#### Selected-factor co-localization across query loci")', reference_coloc_source)
        self.assertIn('t=20 if show_column_annotation else 125', reference_coloc_source)
        self.assertIn('show_tf_annotation_legend', context_source)
        self.assertIn('10 if tf_values_are_percent else 30', context_source)
        self.assertIn('heatmap_column, summary_column = st.columns(2, gap="large")', reference_coloc_source)
        self.assertIn('"#### Factor overlap across clusters"', reference_coloc_source)
        self.assertIn('st.session_state.pop("s_example_pending_coloc", False)', reference_coloc_source)
        self.assertIn('render_factor_annotation_scope', reference_coloc_source)
        self.assertIn('GROUP_ONE_FACTOR', reference_coloc_source)
        self.assertIn('render_factor_annotation_scope', focused_source)
        self.assertGreaterEqual(context_source.count('render_factor_annotation_scope'), 2)
        self.assertNotIn('Max Heatmap Display Ceiling (Log2 CPM)', pseudobulk_source)
        self.assertIn('shared_yaxes="rows"', pattern_source)
        self.assertIn('shared_yaxes="rows"', pseudobulk_source)
        self.assertGreaterEqual(context_source.count('shared_yaxes="rows"'), 2)
        self.assertIn('showticklabels=n_cols <= 25', pattern_source)
        self.assertIn('showticklabels=n_cols <= 25', pseudobulk_source)
        self.assertIn('showticklabels=n_main_cols <= 25', context_source)
        self.assertIn('viewport_fraction=0.5', pattern_source)
        self.assertIn('viewport_fraction=0.5', pseudobulk_source)
        self.assertGreaterEqual(context_source.count('viewport_fraction=0.5'), 7)
        self.assertIn(
            '.st-key-{viewport_key} > [data-testid="stElementContainer"]',
            grouping_source,
        )
        self.assertIn('len(annot_order_s2), minimum=360, maximum=500', context_source)
        self.assertNotIn("⚡ Step 1: Reference Database, Matrix Sparsity & Query BED", context_source)
        self.assertIn('__Target_Background_Gap_', context_source)
        self.assertIn('.index.tolist()[:5]', context_source)

    def test_example_callback_caches_inputs_and_renders_description(self):
        app = AppTest.from_string(
            """
import streamlit as st
from peaksig.example_workflows import activate_example, render_example_banner

st.button(
    "Load example",
    on_click=activate_example,
    args=("reference_sclc",),
    kwargs={
        "description_key": "demo_example_id",
        "upload_key": "demo_upload",
        "state_values": {"demo_database": "Cistrome Tranfac"},
        "pending_keys": ("demo_pending",),
    },
)
render_example_banner("demo_example_id")
""",
            default_timeout=90,
        )
        app.run()
        next(button for button in app.button if button.label == "Load example").click()
        app.run()

        cached = app.session_state["_peaksig_workflow_uploads"]["demo_upload"]
        self.assertEqual(len(cached), 1)
        self.assertEqual(cached[0]["name"], "ASCL1_H2K27ac_SCLC_s.bed")
        self.assertEqual(app.session_state["demo_database"], "Cistrome Tranfac")
        self.assertTrue(app.session_state["demo_pending"])
        self.assertTrue(
            any("SCLC subtype enhancer enrichment" in item.value for item in app.markdown)
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_context_rsid_example_populates_pasted_ids_and_pending_analyses(self):
        app = AppTest.from_string(
            """
import streamlit as st
from peaksig.example_workflows import activate_example, example_text

st.button(
    "Load rsID example",
    on_click=activate_example,
    args=("context_prostate_rsids",),
    kwargs={
        "description_key": "t8_example_id",
        "state_values": {
            "t8_query_input_type": "dbSNP rsIDs",
            "t8_rsid_text": example_text("context_prostate_rsids"),
            "t8_rsid_upstream_bp": 25,
            "t8_rsid_downstream_bp": 25,
        },
        "pending_keys": (
            "t8_example_pending_build",
            "t8_example_pending_fisher",
            "t8_example_pending_group_enrich",
        ),
    },
)
""",
            default_timeout=90,
        )
        app.run()
        next(button for button in app.button if button.label == "Load rsID example").click()
        app.run()
        self.assertEqual(app.session_state["t8_query_input_type"], "dbSNP rsIDs")
        self.assertEqual(
            len(parse_rsid_text(app.session_state["t8_rsid_text"])),
            451,
        )
        self.assertEqual(app.session_state["t8_rsid_upstream_bp"], 25)
        self.assertEqual(app.session_state["t8_rsid_downstream_bp"], 25)
        self.assertTrue(app.session_state["t8_example_pending_build"])
        self.assertTrue(app.session_state["t8_example_pending_fisher"])
        self.assertTrue(app.session_state["t8_example_pending_group_enrich"])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_example_buttons_and_descriptions_are_placed_by_workflow_stage(self):
        sources = {
            name: (PROJECT_ROOT / "views" / name).read_text(encoding="utf-8")
            for name in (
                "tab1_single.py",
                "tab3_multi.py",
                "tab4_pseudobulk.py",
                "tab5_genefilter.py",
                "tab7_single_locus.py",
                "tab8_gwas.py",
            )
        }
        self.assertIn('"🧪 Example 1: TF"', sources["tab3_multi.py"])
        self.assertIn('"🧪 Example 2: H3K27ac"', sources["tab3_multi.py"])
        for source_name in (
            "tab1_single.py",
            "tab4_pseudobulk.py",
            "tab5_genefilter.py",
            "tab7_single_locus.py",
        ):
            self.assertIn('"🧪 Run example"', sources[source_name], source_name)
            self.assertIn("render_example_banner", sources[source_name], source_name)
        self.assertIn('"🧪 BED example"', sources["tab8_gwas.py"])
        self.assertIn('"🧬 rsID example"', sources["tab8_gwas.py"])
        self.assertIn("render_example_banner", sources["tab8_gwas.py"])

        self.assertLess(
            sources["tab3_multi.py"].index('render_example_banner("mb_example_id")'),
            sources["tab3_multi.py"].index("STEP 2: PROTOTYPE ASSIGNMENT"),
        )
        self.assertLess(
            sources["tab4_pseudobulk.py"].index('render_example_banner("pb_example_id")'),
            sources["tab4_pseudobulk.py"].index("STEP 2: DYNAMIC SIGNAL"),
        )
        self.assertIn('"t7_detail_group::default::H3K27ac": "Organ"', sources["tab7_single_locus.py"])
        self.assertIn('"mb_example_pending_cluster"', sources["tab3_multi.py"])
        self.assertIn('"mb_example_pending_enrich"', sources["tab3_multi.py"])
        self.assertIn('"mb_focused_example_pending_build"', sources["tab3_multi.py"])
        self.assertIn('"pb_example_pending_filter"', sources["tab4_pseudobulk.py"])
        self.assertIn('"pb_example_pending_cluster"', sources["tab4_pseudobulk.py"])
        self.assertIn('"pb_example_pending_enrich"', sources["tab4_pseudobulk.py"])
        self.assertIn('"pb_focused_example_pending_build"', sources["tab4_pseudobulk.py"])
        self.assertIn('"t8_example_pending_group_enrich"', sources["tab8_gwas.py"])
        self.assertIn('args=("context_prostate_rsids",)', sources["tab8_gwas.py"])
        self.assertIn('"t8_rsid_text": example_text("context_prostate_rsids")', sources["tab8_gwas.py"])
        self.assertIn('"s_example_pending_coloc"', sources["tab1_single.py"])
        self.assertIn('help="Choose the indexed reference collection', sources["tab1_single.py"])
        self.assertIn('help="Choose the annotation field used to aggregate', sources["tab1_single.py"])

        example_source = (
            PROJECT_ROOT / "peaksig" / "example_workflows.py"
        ).read_text(encoding="utf-8")
        self.assertIn("render_example_highlights", example_source)
        self.assertIn("render_example_download", example_source)
        self.assertIn("rgba(255, 224, 102, 0.20)", example_source)
        self.assertIn("outline: 1.5px solid #B83A3A", example_source)
        for source_name in sources:
            self.assertIn("render_example_download", sources[source_name], source_name)

    def test_manual_uses_ordered_expanders_and_original_tutorial_screenshots(self):
        app = self.authenticated_app()
        next(button for button in app.button if button.label == "Manual & tutorials").click()
        app.run(timeout=90)

        self.assertEqual(
            [item.label for item in app.expander],
            [
                "Input formats",
                "Reference Enrichment",
                "Gene-Centric Enrichment",
                "Locus Explorer",
                "Pattern Enrichment",
                "[Pseudo]bulk Profiling",
                "Dynamic Multi-Level Enrichment Profile",
                "Factor Co-Localization Matrix",
                "Factor Overlap Across Clusters",
                "Prototype Assignment and Binary Landscape Heatmap",
                "Dual Co-Localization Landscape and Focused Factor Profile",
                "Factor Overlap Across Row Groups",
                "Continuous Regulatory Landscape Heatmap",
                "Supervised Binary Landscape Heatmap",
                "Accessibility Signal Distribution by Category",
                "Pan-Cancer RNA-seq Expression Plot",
                "Reference collection selection",
                "Refine factor and sample annotations",
                "Enrichment plot settings",
                "Reference Enrichment co-localization",
                "Dynamic Tree Cut settings",
                "Pseudobulk dynamic signal filtering",
                "Gene input and BED generation",
                "Locus Explorer factor selection",
                "Interpreting results",
                "Reference collections",
                "Reproducibility & limitations",
                "Troubleshooting & support",
            ],
        )
        screenshot_dir = PROJECT_ROOT / "assets" / "manual"
        for number in range(1, 30):
            self.assertTrue((screenshot_dir / f"image{number}.png").is_file())
        visualization_dir = screenshot_dir / "visualizations"
        for number in range(1, 11):
            self.assertTrue(
                (visualization_dir / f"plot_type_{number:02d}.png").is_file()
            )
        reference_selector = next(
            item for item in app.selectbox
            if item.label == "Reference collection details"
        )
        self.assertEqual(
            list(reference_selector.options),
            [
                "ENCODE Histone",
                "ENCODE TFs",
                "ENCODE ATAC (ENCODE only)",
                "CATlas Human Enhancer",
                "TCGA ATAC",
                "NCI-60 (cell line)",
                "SCLC (cell line)",
                "Cistrome Tranfac",
                "Cistrome Chromatin Accessibility",
                "Cistrome Histone",
                "Fetal Lung",
            ],
        )
        download_labels = {item.label for item in app.download_button}
        self.assertTrue(
            {
                "Download ENCODE histone metadata",
                "Download ENCODE TF metadata",
                "Download ENCODE ATAC metadata",
                "Download annotated Cistrome metadata (all collections)",
            }.issubset(download_labels)
        )
        metadata_dir = PROJECT_ROOT / "databases" / "metadata_files_ENCODE"
        for filename in (
            "ENCODE_histone_metadata.tsv",
            "ENCODE_TF_metadata.tsv",
            "ENCODE_atacEncode_metadata.tsv",
        ):
            self.assertTrue((metadata_dir / filename).is_file())
        self.assertTrue(
            (PROJECT_ROOT / "databases" / "cistrome_all_modalities_mapping_final.csv").is_file()
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_context_matrix_sparsity_is_collapsed_and_used_when_building(self):
        app = self.authenticated_app()
        app.button(key="workflow_nav_gwas").click().run(timeout=90)
        panel = next(item for item in app.expander if item.label == "Matrix sparsity")
        self.assertFalse(panel.proto.expanded)
        self.assertTrue(panel.checkbox[0].value)
        self.assertEqual(panel.slider[0].value, 95)
        self.assertFalse(any("Single-base loci are supported" in item.value for item in app.caption))

        loci = [f"chr1:{i}-{i + 1}" for i in range(4)]
        bed = "".join(f"chr1\t{i}\t{i + 1}\n" for i in range(4)).encode()
        matrix = pd.DataFrame({"common": [1, 1, 1, 0], "rare": [1, 0, 0, 0]}, index=loci)
        metadata = pd.DataFrame({"track_name": ["common", "rare"], "Factor": ["X", "Y"], "Organ": ["A", "B"]})
        app.file_uploader(key="t8_bed_file").set_value(("single-bases.bed", bed, "text/plain"))
        panel.checkbox[0].uncheck()
        panel.slider[0].set_value(50)
        with patch("views.tab8_gwas._build_context_reference_matrix", return_value=matrix), patch(
            "views.tab8_gwas.get_cached_metadata_for_db", return_value=metadata,
        ):
            app.button(key="t8_btn_run").click().run(timeout=90)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual(len(app.error), 0, [item.value for item in app.error])
        settings = app.session_state["t8_matrix_filter_settings"]
        self.assertFalse(settings["drop_zero_rows"])
        self.assertEqual(settings["max_zero_pct"], 0.50)
        pd.testing.assert_frame_equal(app.session_state["t8_filtered_base_matrix"], matrix[["common"]])

    def test_context_explorer_analysis_workflow_excludes_motif_analysis(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "gwas"
        app.session_state["t8_executed"] = True
        app.session_state["t8_active_db"] = "ENCODE Histone"
        app.session_state["t8_filtered_base_matrix"] = pd.DataFrame(
            {"synthetic_track": [1, 0]},
            index=["chr1:100-140", "chr1:200-240"],
        )
        app.session_state["t8_raw_dense_matrix"] = app.session_state["t8_filtered_base_matrix"].copy()
        app.session_state["t8_analysis_workflow"] = "Motif analysis"
        app.run(timeout=120)

        workflow = next(
            item for item in app.selectbox
            if item.label == "Analysis workflow"
        )
        self.assertEqual(
            workflow.options,
            [
                "Unsupervised clustering & landscape",
                "Supervised two-group specificity",
            ],
        )
        self.assertNotIn("Motif analysis", workflow.options)
        self.assertEqual(workflow.value, "Unsupervised clustering & landscape")
        self.assertNotIn(
            "⬇️ Download Prepared ZIP",
            [item.label for item in app.download_button],
        )
        prepare_export = next(
            item for item in app.button
            if item.label == "📦 Prepare Matrix + Annotations"
        )
        prepare_export.click()
        app.run(timeout=120)
        self.assertIn(
            "⬇️ Download Prepared ZIP",
            [item.label for item in app.download_button],
        )
        self.assertIsNotNone(app.session_state["t8_matrix_download_bundle"])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        next(button for button in app.button if button.label == "Reference Enrichment").click()
        app.run(timeout=90)
        next(button for button in app.button if button.label == "Epigenetic Context Explorer").click()
        app.run(timeout=120)

        self.assertEqual(app.session_state["_peaksig_workflow_route"], "gwas")
        self.assertIsNotNone(app.session_state["t8_matrix_download_bundle"])
        saved_context = app.session_state["_peaksig_workflow_states"]["gwas"]
        self.assertNotIn("t8_prepare_matrix_annotations", saved_context)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_context_large_display_preserves_fitted_assignments(self):
        n_loci = 200_000
        columns = [f"track_{i}" for i in range(7)]
        metadata = pd.DataFrame({
            "track_name": columns,
            "Factor": ["H3K27ac"] * len(columns),
            "Organ": [f"Organ {i}" for i in range(len(columns))],
        })
        values = np.ones((n_loci, len(columns)), dtype=np.uint8)
        rows = np.arange(n_loci)
        values[rows, rows % len(columns)] = 0
        matrix = pd.DataFrame(values, index=[f"chr1:{i}-{i+1}" for i in rows], columns=columns)
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "gwas"
        app.session_state["t8_executed"] = True
        app.session_state["t8_active_db"] = "ENCODE Histone"
        app.session_state["t8_filtered_base_matrix"] = matrix
        app.session_state["t8_dist_show_pts"] = False
        with patch("views.tab8_gwas.get_cached_metadata_for_db", return_value=metadata):
            app.run(timeout=90)
            app.number_input(key="t8_heatmap_max_rows").set_value(200_000)
            app.number_input(key="t8_max_peaks").set_value(1000)
            app.button(key="t8_run_cluster_btn").click().run(timeout=90)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual(len(app.session_state["t8_cluster_df"]), 1000)
        figure = app.session_state["t8_heatmap_fig"]
        largest = max((trace for trace in figure.data if trace.type == "heatmap"), key=lambda t: t.z.size)
        self.assertEqual(largest.z.shape[0], n_loci)
        self.assertIn("199,000 assigned for display only", figure.layout.title.text)

    def test_pseudobulk_heatmap_handles_constant_sample_column(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "pseudobulk"
        peak_count = 500
        app.session_state["pb_cont_mat"] = pd.DataFrame(
            {
                "Variable_A": np.linspace(0.0, 12.0, peak_count),
                "Variable_B": np.cos(np.linspace(0.0, 8.0, peak_count)) + 3.0,
                "Constant_sample": np.full(peak_count, 5.0),
            },
            index=[f"chr1:{index * 100}-{index * 100 + 50}" for index in range(peak_count)],
        )
        app.session_state["pb_filtered_mat"] = app.session_state["pb_cont_mat"].copy()
        app.session_state["pb_step1_done"] = True
        app.session_state["pb_step2_done"] = True
        app.run(timeout=90)

        next(
            button for button in app.button
            if button.label == "🚀 Run Clustering & Generate Heatmap"
        ).click()
        app.run(timeout=90)

        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertTrue(app.session_state["pb_step3_done"])
        self.assertTrue(
            any("Constant_sample" in item.value for item in app.warning),
            [item.value for item in app.warning],
        )

    def test_restores_workflow_parameters_results_and_uploads(self):
        app = self.authenticated_app()
        next(button for button in app.button if button.label == "Pattern Enrichment").click()
        app.run(timeout=90)
        next(
            item for item in app.radio
            if item.label == "Choose Input Format to Binarize"
        ).set_value("Load Pre-computed Binary Matrix (.csv/.tsv/.txt)")
        app.run(timeout=90)

        matrix_bytes = b"Peak_ID\tS1\tS2\nchr1:100-200\t1\t0\n"
        next(
            item for item in app.file_uploader
            if item.label == "Upload Binary Matrix File"
        ).set_value(("persisted-matrix.tsv", matrix_bytes, "text/tab-separated-values"))
        app.run(timeout=90)

        app.session_state["mb_step4_done"] = True
        app.session_state["mb_result_probe"] = {"rows": 1}
        next(button for button in app.button if button.label == "Reference Enrichment").click()
        app.run(timeout=90)

        saved = app.session_state["_peaksig_workflow_states"]["multi_sample"]
        self.assertEqual(
            saved["mb_input_mode_choice"],
            "Load Pre-computed Binary Matrix (.csv/.tsv/.txt)",
        )
        self.assertTrue(saved["mb_step4_done"])
        self.assertEqual(saved["mb_result_probe"], {"rows": 1})

        next(button for button in app.button if button.label == "Pattern Enrichment").click()
        app.run(timeout=90)

        self.assertEqual(
            app.session_state["mb_input_mode_choice"],
            "Load Pre-computed Binary Matrix (.csv/.tsv/.txt)",
        )
        self.assertTrue(app.session_state["mb_step4_done"])
        self.assertEqual(app.session_state["mb_result_probe"], {"rows": 1})
        cached_upload = app.session_state["_peaksig_workflow_uploads"]["mb_binary_file_0"][0]
        self.assertEqual(cached_upload["name"], "persisted-matrix.tsv")
        self.assertEqual(cached_upload["data"], matrix_bytes)
        captions = [item.value for item in app.caption]
        self.assertIn("Using 1 previously loaded file.", captions)
        self.assertFalse(any("persisted-matrix.tsv" in caption for caption in captions))
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_key_controls_for_every_workflow_exist(self):
        app = self.authenticated_app()
        button_labels = set()
        uploader_labels = set()
        bed_uploaders = []
        for route_key in (
            "region_enrichment",
            "multi_sample",
            "pseudobulk",
            "gene_centric",
            "liftover",
            "rsid_converter",
            "single_locus",
            "gwas",
            "tcga",
        ):
            app.session_state["_peaksig_workflow_route"] = route_key
            app.run(timeout=90)
            button_labels.update(button.label for button in app.button)
            uploader_labels.update(uploader.label for uploader in app.file_uploader)
            bed_uploaders.extend(
                uploader for uploader in app.file_uploader
                if "bed" in set(uploader.allowed_type or [])
            )
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        expected_buttons = {
            "🚀 Run Analysis",
            "🔨 Ingest & Build Matrix",
            "📥 Load Matrix & Metadata",
            "🚀 Run Analysis",
            "🚀 Run Lift Over",
            "Convert rsIDs to BED",
            "🚀 Search Locus",
            "📈 Run Kaplan-Meier Analysis for ACC",
        }
        expected_uploaders = {
            "Upload BED/narrowPeak/broadPeak",
            "Upload Continuous Count/Signal Matrix (TSV, CSV, or .GZ)",
            "Upload Target Gene List",
            "Upload BED file to Lift Over",
            "Upload rsID list",
            "Upload BED/narrowPeak/broadPeak/VCF (hg38):",
        }
        self.assertTrue(expected_buttons <= button_labels, expected_buttons - button_labels)
        self.assertTrue(expected_uploaders <= uploader_labels, expected_uploaders - uploader_labels)
        for uploader in bed_uploaders:
            allowed_types = set(uploader.allowed_type or [])
            self.assertIn("narrowPeak", allowed_types, uploader.label)
            self.assertIn("broadPeak", allowed_types, uploader.label)

    def test_rsid_conversion_utility_maps_and_expands_hg38_intervals(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "rsid_converter"
        app.run(timeout=90)

        self.assertIn("Paste dbSNP rsIDs", [item.label for item in app.text_area])
        self.assertIn("Upload rsID list", [item.label for item in app.file_uploader])
        number_inputs = {item.label: item.value for item in app.number_input}
        self.assertEqual(number_inputs["Upstream of start (bp)"], 25)
        self.assertEqual(number_inputs["Downstream of end (bp)"], 25)

        next(item for item in app.text_area if item.label == "Paste dbSNP rsIDs").set_value(
            "rs775809821"
        )
        app.run(timeout=90)
        next(item for item in app.button if item.label == "Convert rsIDs to BED").click()
        app.run(timeout=90)

        result = app.session_state["rsid_conversion_result"]
        self.assertEqual(result["bed"], b"chr1\t9993\t10045\trs775809821\n")
        self.assertEqual(result["input_count"], 1)
        self.assertEqual(result["mapped_id_count"], 1)
        self.assertIn("Download hg38 BED", [item.label for item in app.get("download_button")])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_single_locus_executes_real_engine(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "single_locus"
        app.run(timeout=90)
        search_buttons = [button for button in app.button if button.label == "🚀 Search Locus"]
        self.assertEqual(len(search_buttons), 1)
        search_buttons[0].click()
        app.run(timeout=120)
        self.assertTrue(app.session_state["sl_executed"])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual(len(app.error), 0, [item.value for item in app.error])
        self.assertGreaterEqual(len(app.dataframe), 1)

    def test_single_locus_allows_single_track_references_and_uses_jaccard_bars(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "single_locus"
        app.session_state["sl_db"] = "CATlas Human Enhancer"
        app.session_state["sl_active_db"] = "CATlas Human Enhancer"
        app.session_state["sl_executed"] = True
        app.session_state["sl_run_time"] = 0.1
        app.session_state["sl_query_coords"] = ("chr1", 100, 200)
        app.session_state["sl_res_master"] = pd.DataFrame(
            {
                "track_id": [1, 2],
                "track_name": ["Alveolar_Type_1", "Alveolar_Type_2"],
                "Factor": ["Alveolar_Type_1", "Alveolar_Type_2"],
                "Ontology": ["ATAC", "ATAC"],
                "Exact Track Hits": [1, 1],
                "Total Track Peaks": [1000, 1200],
                "Track Jaccard": [0.12, 0.08],
            }
        )
        app.run(timeout=90)

        search_button = next(button for button in app.button if button.label == "🚀 Search Locus")
        self.assertFalse(search_button.disabled)
        chart = next(item for item in app.get("plotly_chart") if item.key == "t7_plot_jaccard")
        specification = json.loads(chart.proto.spec)
        self.assertEqual({trace["type"] for trace in specification["data"]}, {"bar"})
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_cistrome_factor_and_organ_controls_render(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "region_enrichment"
        app.session_state["tab1_executed"] = True
        app.session_state["s_db_active"] = "Cistrome Tranfac"
        app.session_state["s_run_time"] = 0.1
        app.session_state["s_boxplot_min_row_n"] = 1
        app.session_state["s_multi_res"] = {
            "query.bed": pd.DataFrame(
                {
                    "track_id": [1, 2, 3, 4],
                    "track_name": ["A", "B", "C", "D"],
                    "track_bins_total": [2000] * 4,
                    "giggle_score": [8.0, 7.0, 4.0, 3.0],
                    "odds_ratio": [4.0, 3.0, 2.0, 1.5],
                    "Log2OR": [2.0, 1.58, 1.0, 0.58],
                    "fisher_pvalue": [0.001, 0.002, 0.01, 0.02],
                    "FDR_qval": [0.004, 0.004, 0.02, 0.02],
                    "Observed Hits": [5, 4, 3, 2],
                    "Factor": ["AR", "AR", "FOXA1", "FOXA1"],
                    "Ontology": ["LNCaP", "VCaP", "LNCaP", "VCaP"],
                    "broad_tissue": ["Male Reproductive"] * 4,
                    "tissue": ["Prostate"] * 4,
                    "biotype": ["Cancer cell line"] * 4,
                    "classification": ["cell line"] * 4,
                    "cancer": ["Cancer"] * 4,
                }
            )
        }
        app.run(timeout=90)
        labels = [item.label for item in app.selectbox]
        self.assertIn("Target Factor", labels)
        self.assertIn("Grouping Annotation", labels)
        filters = next(panel for panel in app.expander if panel.label == "Annotation filters")
        self.assertIn("Filter Grouping Annotation", [item.label for item in filters.selectbox])
        self.assertIn("Cancer status to keep", [item.label for item in filters.selectbox])
        self.assertIn("Fill categories to keep", [item.label for item in filters.multiselect])
        settings = next(panel for panel in app.expander if panel.label == "🎨 Plot settings")
        self.assertIn("Select Plotting Metric", [item.label for item in settings.selectbox])
        header = next(item.proto.body for item in app.get("html") if '<header class="peaksig-page-header">' in item.proto.body)
        self.assertIn(">Reference Enrichment</h1>", header)
        self.assertIn("Compare query regions", header)
        self.assertNotIn(">Enrichment<", header)
        self.assertIn("**ENRICHMENT**", [item.value for item in app.sidebar.markdown])
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_sclc_single_factor_defaults_to_all_subtype_groups(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "region_enrichment"
        subtypes = ["ASCL1+"] * 6 + ["NEUROD1+"] * 3 + ["POU2F3+"] * 4 + ["YAP1+"]
        app.session_state["s_db"] = "SCLC (cell line)"
        app.session_state["tab1_executed"] = True
        app.session_state["s_db_active"] = "SCLC (cell line)"
        app.session_state["s_run_time"] = 0.1
        app.session_state["s_boxplot_min_row_n"] = 1
        app.session_state["s_multi_res"] = {
            "query.bed": pd.DataFrame(
                {
                    "track_id": list(range(14)),
                    "track_name": [f"SCLC_{index}" for index in range(14)],
                    "track_bins_total": [2000] * 14,
                    "giggle_score": [float(index + 1) for index in range(14)],
                    "odds_ratio": [2.0] * 14,
                    "Log2OR": [1.0] * 14,
                    "fisher_pvalue": [0.01] * 14,
                    "FDR_qval": [0.02] * 14,
                    "Observed Hits": [10] * 14,
                    "Factor": ["H3K27ac"] * 14,
                    "Subtype": subtypes,
                    "Ontology": [f"Line {index}" for index in range(14)],
                }
            )
        }
        app.run(timeout=90)

        top_groups = next(
            item for item in app.number_input if item.label == "Top Factors/Groups"
        )
        target_factor = next(item for item in app.selectbox if item.label == "Target Factor")
        grouping_annotation = next(
            item for item in app.selectbox if item.label == "Grouping Annotation"
        )
        self.assertEqual(target_factor.value, "H3K27ac")
        self.assertEqual(grouping_annotation.value, "Subtype")
        self.assertEqual(top_groups.value, 4)
        chart = next(item for item in app.get("plotly_chart") if item.key == "t1_group_box_0")
        elements = list(app.main)
        runtime = next(element for element in app.caption if element.value == "Execution time: 0.10 seconds")
        self.assertGreater(elements.index(runtime), elements.index(chart))
        specification = json.loads(chart.proto.spec)
        plotted_groups = {
            value
            for trace in specification["data"]
            for value in trace.get("y", [])
        }
        self.assertEqual(plotted_groups, {"ASCL1+", "NEUROD1+", "POU2F3+", "YAP1+"})
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_catlas_and_fetal_lung_render_bars_in_reference_enrichment(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "region_enrichment"
        result_frame = pd.DataFrame(
            {
                "track_id": [1, 2],
                "track_name": ["Alveolar_Type_1", "Alveolar_Type_2"],
                "track_bins_total": [2000, 2000],
                "giggle_score": [120.0, 85.0],
                "odds_ratio": [2.0, 1.5],
                "Log2OR": [1.0, 0.58],
                "fisher_pvalue": [0.01, 0.02],
                "FDR_qval": [0.02, 0.03],
                "Observed Hits": [5, 4],
                "Factor": ["Alveolar_Type_1", "Alveolar_Type_2"],
                "Ontology": ["ATAC", "ATAC"],
            }
        )

        for database_name in ("CATlas Human Enhancer", "Fetal Lung"):
            app.session_state["tab1_executed"] = True
            app.session_state["s_db_active"] = database_name
            app.session_state["s_run_time"] = 0.1
            app.session_state["s_multi_res"] = {"query.bed": result_frame}
            app.run(timeout=90)

            chart = next(item for item in app.get("plotly_chart") if item.key == "t1_box_nogroup_0")
            specification = json.loads(chart.proto.spec)
            self.assertTrue(specification["data"])
            self.assertEqual({trace["type"] for trace in specification["data"]}, {"bar"})
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

    def test_multi_sample_driver_discovery_has_factor_and_organ_controls(self):
        app = self.authenticated_app()
        app.session_state["_peaksig_workflow_route"] = "multi_sample"
        app.session_state["mb_step2_done"] = True
        app.session_state["mb_consensus_df"] = pd.DataFrame(
            {"S1": [1, 0], "S2": [0, 1]},
            index=["chr1:1-10", "chr1:20-30"],
        )
        app.session_state["mb_display_matrix"] = app.session_state["mb_consensus_df"][["S2", "S1"]].copy()
        app.session_state["mb_cluster_df"] = pd.DataFrame(
            {
                "peak_id": ["chr1:1-10", "chr1:20-30"],
                "cluster": [1, 2],
            }
        )
        app.session_state["mb_step3_done"] = True
        app.session_state["mb_active_enrich_db"] = "ENCODE Histone"
        rows = []
        for cluster_id in (1, 2):
            for index, (factor, organ) in enumerate(
                (("AR", "Prostate"), ("AR", "Prostate"), ("FOXA1", "Liver"), ("FOXA1", "Liver")),
                start=1,
            ):
                rows.append(
                    {
                        "Cluster_ID": cluster_id,
                        "Cluster": f"Prototype {cluster_id}",
                        "track_id": cluster_id * 10 + index,
                        "track_name": f"ENCODE_{cluster_id}_{index}",
                        "Factor": factor,
                        "broad_organ": organ,
                        "Log2OR": float(index),
                        "giggle_score": float(index * 10),
                        "MinusLog10Pval": float(index),
                        "exact_overlap_query_peaks": index,
                        "Overlap_Ratio": 0.5,
                        "OR": float(index + 1),
                        "Pval": 0.01,
                        "FDR_qval": 0.02,
                    }
                )
        result_frame = pd.DataFrame(rows)
        app.session_state["mb_enrich_res"] = result_frame
        app.run(timeout=90)

        selectbox_labels = [item.label for item in app.selectbox]
        multiselect_labels = [item.label for item in app.multiselect]
        number_input_labels = [item.label for item in app.number_input]
        self.assertIn("Target Factor", selectbox_labels)
        self.assertIn("Grouping Annotation", selectbox_labels)
        self.assertIn("Filter Grouping Annotation", selectbox_labels)
        self.assertIn(
            "Select factor(s) from ENCODE Histone",
            multiselect_labels,
        )
        self.assertIn("Top Factors/Groups", number_input_labels)
        filters = next(panel for panel in app.expander if panel.label == "Annotation filters")
        self.assertIn("Filter Grouping Annotation", [item.label for item in filters.selectbox])
        self.assertIn(
            "🧬 Build Focused Co-localization Matrix",
            [item.label for item in app.button],
        )
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])

        app.button(key="workflow_nav_pseudobulk").click().run(timeout=90)
        app.session_state["pb_step3_done"] = True
        app.session_state["pb_cluster_df"] = pd.DataFrame({"cluster": [1, 2]})
        app.session_state["pb_step4_done"] = True
        app.session_state["pb_active_enrich_db"] = "ENCODE Histone"
        app.session_state["pb_enrich_res"] = result_frame
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        filters = next(panel for panel in app.expander if panel.label == "Annotation filters")
        settings = next(panel for panel in app.expander if panel.label == "🎨 Plot settings")
        self.assertIn("Filter Grouping Annotation", [item.label for item in filters.selectbox])
        self.assertIn("Select Plotting Metric", [item.label for item in settings.selectbox])
        self.assertEqual(app.number_input(key="pb_step4_top_groups_v2").value, 25)

    def test_epigenetic_context_annotation_and_plot_settings_are_separate_per_mode(self):
        app = AppTest.from_string("""
import pandas as pd
import streamlit as st
from views.tab8_gwas import _render_context_annotation_refinement

frame = pd.DataFrame({'Factor': ['AR', 'FOXA1'], 'Organ': ['Prostate', 'Liver']})
for mode in ('unsup', 'super'):
    st.session_state[f'{mode}_options'] = _render_context_annotation_refinement(
        frame, factor='ALL Factors', grouping='Organ', filter_key=f'{mode}_filter',
        boxplot_key=f'{mode}_box', metric_key=f'{mode}_metric', dot_size_key=f'{mode}_dots',
    )
""")
        app.run()
        filters = [panel for panel in app.expander if panel.label == "Annotation filters"]
        settings = [panel for panel in app.expander if panel.label == "🎨 Plot settings"]
        self.assertEqual(len(filters), 2)
        self.assertEqual(len(settings), 2)
        for panel in filters:
            self.assertEqual([item.label for item in panel.selectbox], ["Filter Grouping Annotation"])
        for panel in settings:
            self.assertEqual(panel.radio[0].label, "Dot Size Represents:")
            self.assertIn("Select Plotting Metric", [item.label for item in panel.selectbox])
        filters[0].selectbox[0].select("Organ")
        settings[0].radio[0].set_value("Number of Database Tracks")
        app.run()
        filters = [panel for panel in app.expander if panel.label == "Annotation filters"]
        filters[0].multiselect[0].set_value(["Prostate"])
        app.run()
        unsup = app.session_state["unsup_options"]
        supervised = app.session_state["super_options"]
        self.assertEqual(unsup[0], {"column": "Organ", "values": ["Prostate"]})
        self.assertEqual(unsup[3], "Number of Database Tracks")
        self.assertIsNone(supervised[0])
        self.assertEqual(supervised[3], "Enrichment Score")
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])


if __name__ == "__main__":
    unittest.main()
