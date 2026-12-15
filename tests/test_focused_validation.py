import unittest
from pathlib import Path

import pandas as pd

from views.focused_validation import _cluster_scaffold, _factor_ranking


class FocusedValidationTests(unittest.TestCase):
    def test_factor_defaults_use_descending_median_score(self):
        results = pd.DataFrame(
            {
                "Factor": ["A", "A", "B", "B", "C"],
                "giggle_score": [2.0, 8.0, 7.0, 9.0, 3.0],
            }
        )

        ranked, factor_column = _factor_ranking(results, "giggle_score")

        self.assertEqual(factor_column, "Factor")
        self.assertEqual(ranked, ["B", "A", "C"])

    def test_cluster_scaffold_preserves_peak_order(self):
        row_indices, colors, centers = _cluster_scaffold([1, 1, 2, 2], "Prototype")

        self.assertEqual(row_indices, [0, 0, 1, 1])
        self.assertEqual([item["text"] for item in centers], ["P1", "P2"])
        self.assertEqual(len(colors), 4)

        _, _, cluster_centers = _cluster_scaffold([1, 1, 2, 2], "Cluster")
        self.assertEqual([item["text"] for item in cluster_centers], ["C1", "C2"])

    def test_focused_validation_reuses_displayed_matrices(self):
        pattern_source = Path("views/tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = Path("views/tab4_pseudobulk.py").read_text(encoding="utf-8")
        focused_source = Path("views/focused_validation.py").read_text(encoding="utf-8")

        self.assertIn("st.session_state['mb_display_matrix'] = ordered_bin.copy()", pattern_source)
        self.assertIn("st.session_state['mb_display_groups'] = list(sample_groups)", pattern_source)
        self.assertIn('get("mb_display_matrix")', pattern_source)
        self.assertIn('get("mb_display_groups")', pattern_source)
        self.assertIn("st.session_state['pb_display_matrix'] = ordered_log2.copy()", pseudobulk_source)
        self.assertIn("st.session_state['pb_display_groups'] = list(sample_groups)", pseudobulk_source)
        self.assertIn('get("pb_display_matrix")', pseudobulk_source)
        self.assertIn('get("pb_display_groups")', pseudobulk_source)
        self.assertIn("PSEUDOBULK_HEATMAP_COLUMN_FONT_SIZE = 16", pseudobulk_source)
        self.assertIn("PSEUDOBULK_HEATMAP_TITLE_FONT_SIZE = 20", pseudobulk_source)
        self.assertIn("PSEUDOBULK_HEATMAP_LEGEND_FONT_SIZE = 14", pseudobulk_source)
        self.assertIn("PSEUDOBULK_HEATMAP_LEGEND_TITLE_FONT_SIZE = 15", pseudobulk_source)
        self.assertIn("PSEUDOBULK_HEATMAP_LEGEND_MARKER_SIZE = 12", pseudobulk_source)
        self.assertIn(
            "column_label_font_size=PSEUDOBULK_HEATMAP_COLUMN_FONT_SIZE",
            pseudobulk_source,
        )
        self.assertIn("PATTERN_HEATMAP_COLUMN_FONT_SIZE = 16", pattern_source)
        self.assertIn("PATTERN_HEATMAP_TITLE_FONT_SIZE = 20", pattern_source)
        self.assertIn("PATTERN_HEATMAP_LEGEND_FONT_SIZE = 14", pattern_source)
        self.assertIn("PATTERN_HEATMAP_LEGEND_TITLE_FONT_SIZE = 15", pattern_source)
        self.assertIn("PATTERN_HEATMAP_LEGEND_MARKER_SIZE = 12", pattern_source)
        self.assertIn("size=PATTERN_HEATMAP_COLUMN_FONT_SIZE", pattern_source)
        self.assertIn(
            "column_label_font_size=PATTERN_HEATMAP_COLUMN_FONT_SIZE",
            pattern_source,
        )
        self.assertIn(
            "column_label_font_size=column_label_font_size",
            focused_source,
        )

    def test_focused_sections_are_outside_result_tabs(self):
        pattern_source = Path("views/tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = Path("views/tab4_pseudobulk.py").read_text(encoding="utf-8")

        self.assertGreater(pattern_source.index('step_title="Step 4"'), pattern_source.index("for tab_idx, cid"))
        self.assertGreater(pseudobulk_source.index('step_title="Step 5"'), pseudobulk_source.index("for tab_idx, cid"))

    def test_pseudobulk_focused_heatmap_reuses_step3_colour_ceiling(self):
        source = Path("views/tab4_pseudobulk.py").read_text(encoding="utf-8")

        self.assertIn("st.session_state['pb_display_ceiling'] = float(max_log2_ceiling)", source)
        self.assertIn('continuous_ceiling=st.session_state.get("pb_display_ceiling")', source)

    def test_consolidated_tables_are_detailed_only_and_follow_focused_validation(self):
        pattern_source = Path("views/tab3_multi.py").read_text(encoding="utf-8")
        pseudobulk_source = Path("views/tab4_pseudobulk.py").read_text(encoding="utf-8")

        self.assertNotIn('"Table Format"', pattern_source)
        self.assertNotIn('"Table Format"', pseudobulk_source)
        self.assertGreater(
            pattern_source.index("Consolidated Multi-Prototype Results"),
            pattern_source.index('step_title="Step 4"'),
        )
        self.assertGreater(
            pseudobulk_source.index("Consolidated Multi-Cluster Results"),
            pseudobulk_source.index('step_title="Step 5"'),
        )

    def test_focused_search_inputs_are_buffered_in_forms(self):
        focused_source = Path("views/focused_validation.py").read_text(encoding="utf-8")
        motif_source = Path("views/motif_analysis.py").read_text(encoding="utf-8")

        self.assertIn('st.form(f"{key_prefix}_factor_form"', focused_source)
        self.assertIn("st.form_submit_button(", focused_source)
        self.assertIn('st.form(f"{key_prefix}_overlay_form"', motif_source)


if __name__ == "__main__":
    unittest.main()
