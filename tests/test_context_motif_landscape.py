import unittest
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from peaksig.motifs import MotifScanResult
from views.motif_analysis import _select_focused_scan_result
from views.tab8_gwas import (
    _rank_focused_factors,
    _style_context_distribution_figure,
    generate_combined_landscape_with_mini_hm,
)


class FocusedMotifLandscapeTests(unittest.TestCase):
    def test_context_heatmap_typography_is_shared_across_workflows(self):
        source = Path("views/tab8_gwas.py").read_text(encoding="utf-8")

        self.assertIn("CONTEXT_HEATMAP_COLUMN_FONT_SIZE = 16", source)
        self.assertIn("CONTEXT_HEATMAP_TITLE_FONT_SIZE = 20", source)
        self.assertIn("CONTEXT_HEATMAP_LEGEND_FONT_SIZE = 14", source)
        self.assertIn("CONTEXT_HEATMAP_LEGEND_TITLE_FONT_SIZE = 15", source)
        self.assertIn("CONTEXT_HEATMAP_LEGEND_MARKER_SIZE = 12", source)
        self.assertEqual(
            source.count("column_label_font_size=CONTEXT_HEATMAP_COLUMN_FONT_SIZE"),
            2,
        )

    def test_context_distribution_matches_enrichment_typography(self):
        figure = go.Figure(go.Box(x=[10, 20], y=["A", "B"], orientation="h"))
        figure.update_layout(title="Accessibility distribution")

        _style_context_distribution_figure(figure)

        self.assertEqual(figure.layout.font.size, 18)
        self.assertEqual(figure.layout.title.font.size, 20)
        self.assertEqual(figure.layout.xaxis.tickfont.size, 17)
        self.assertEqual(figure.layout.xaxis.title.font.size, 19)
        self.assertEqual(figure.layout.yaxis.tickfont.size, 17)
        self.assertEqual(figure.layout.yaxis.title.font.size, 19)

    @staticmethod
    def scan_result(loci):
        matrix = pd.DataFrame({"MA0001.1": [1] * len(loci)}, index=loci)
        return MotifScanResult(
            binary=matrix,
            counts=matrix.copy(),
            scores=matrix.astype(float),
            positions=pd.DataFrame(),
            thresholds=pd.DataFrame(),
            settings={
                "minimum_centered_window_bp": 100,
                "fpr": 0.01,
                "gc_matched_threshold_background": True,
                "random_seed": 42,
            },
        )

    def test_direct_overlay_is_independent_of_external_background_scan(self):
        loci = ["chr1:10-20", "chr1:30-40", "chr1:50-60"]
        direct = self.scan_result(loci)
        external = self.scan_result(["chr1:10-20", "external-background"])

        selected, source = _select_focused_scan_result(
            direct,
            external,
            loci,
            ["MA0001.1"],
            minimum_window=100,
            fpr=0.01,
            gc_matched=True,
            random_seed=42,
        )
        self.assertIs(selected, direct)
        self.assertEqual(source, "direct full-locus overlay scan")

    def test_motif_matrix_is_rendered_as_third_aligned_heatmap(self):
        loci = ["chr1:10-20", "chr1:30-40", "chr1:50-60"]
        main = pd.DataFrame({"track_a": [1, 0, 1], "track_b": [0, 1, 1]}, index=loci)
        tf = pd.DataFrame({"tf_track_a": [1, 0, 1], "tf_track_b": [0, 1, 0]}, index=loci)
        motifs = pd.DataFrame({"TFAP2A — MA0001.1": [1, 0, 1]}, index=loci)

        figure = generate_combined_landscape_with_mini_hm(
            main_mat_df=main,
            main_col_groups=["A", "B"],
            main_group_col_name="group",
            tf_sub_mat=tf,
            tf_col_factors=["TF1", "TF1"],
            ordered_loci=loci,
            selected_factors=["TF1"],
            row_clusters_or_classes=[0, 0, 1],
            row_color_map=[[0, "#111111"], [0.5, "#111111"], [0.5, "#999999"], [1, "#999999"]],
            cluster_centers=[{"cluster": 0, "center": 0.5, "text": "A"}, {"cluster": 1, "center": 2, "text": "B"}],
            motif_mat_df=motifs,
            motif_display_mode="Binary occurrence",
        )

        self.assertEqual(len(figure.data), 9)
        motif_trace = figure.data[-1]
        self.assertEqual(list(motif_trace.x), ["TFAP2A — MA0001.1"])
        self.assertEqual(motif_trace.z.shape, (3, 1))
        self.assertIn("Motif Profile", figure.layout.title.text)
        tf_trace = figure.data[-2]
        main_trace = figure.data[-3]
        self.assertEqual(main_trace.customdata[1][0][2], "chr1:30-40")
        self.assertIn("Coordinate", main_trace.hovertemplate)
        self.assertEqual(tf_trace.customdata[2][0][1], "chr1:50-60")
        self.assertIn("Coordinate", tf_trace.hovertemplate)
        self.assertEqual(motif_trace.customdata[0][0], "chr1:10-20")
        self.assertIn("Coordinate", motif_trace.hovertemplate)
        self.assertEqual(tf_trace.colorbar.orientation, "h")
        self.assertEqual(motif_trace.colorbar.orientation, "h")
        self.assertLess(tf_trace.colorbar.x, motif_trace.colorbar.x)
        self.assertLess(tf_trace.colorbar.y, 0)
        self.assertLess(motif_trace.colorbar.y, 0)

    def test_focused_factors_are_median_ranked_from_significant_target_only(self):
        results = pd.DataFrame(
            {
                "Category": [
                    "Significant in Target",
                    "Significant in Target",
                    "Significant in Target",
                    "Significant in Target",
                    "Significant in Background",
                ],
                "Factor": ["A", "A", "B", "C", "BACKGROUND_ONLY"],
                "track_id": [1, 2, 3, 4, 5],
                "giggle_score": [8.0, 10.0, 12.0, 4.0, 1000.0],
            }
        )

        ranked = _rank_focused_factors(results, "giggle_score")

        self.assertEqual(ranked[:3], ["B", "A", "C"])
        self.assertNotIn("BACKGROUND_ONLY", ranked)


if __name__ == "__main__":
    unittest.main()
