import unittest
from pathlib import Path

import pandas as pd
import plotly.express as px

from views.tab7_single_locus import (
    build_locus_binding_summary,
    locus_source_columns,
    locus_split_color_map,
    move_locus_x_axis_to_top,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LocusExplorerTests(unittest.TestCase):
    def test_locus_plots_move_axis_title_and_labels_to_top(self):
        figure = px.bar(pd.DataFrame({"score": [1, 2], "label": ["A", "B"]}), x="score", y="label")
        figure = move_locus_x_axis_to_top(figure)
        self.assertEqual(figure.layout.xaxis.side, "top")
        self.assertEqual(figure.layout.xaxis.tickfont.size, 17)
        self.assertEqual(figure.layout.xaxis.title.font.size, 19)
        self.assertNotIn("xaxis2", figure.layout)
        self.assertEqual(figure.layout.yaxis.tickfont.size, 17)
        self.assertEqual(figure.layout.yaxis.title.font.size, 19)

    def test_cancer_split_uses_stable_red_and_blue_colors(self):
        color_map = locus_split_color_map("Cancer status")
        self.assertEqual(color_map["Cancer"], "#EF3F43")
        self.assertEqual(color_map["Non-cancer"], "#3B82C4")
        self.assertIsNone(locus_split_color_map("Source / sample class"))

    def setUp(self):
        self.mapping = pd.DataFrame(
            {
                "track_id": range(1, 9),
                "track_name": [f"track_{index}" for index in range(1, 9)],
                "Factor": ["AR"] * 4 + ["FOXA1"] * 4,
                "cancer": ["cancer", "cancer", "no", "no"] * 2,
                "classification": ["cell line", "tissue", "cell line", "tissue"] * 2,
                "db_origin": ["ENCODE TFs"] * 8,
            }
        )
        self.hits = pd.DataFrame({"track_id": [1, 3, 4, 5, 6]})

    def test_cancer_split_uses_subgroup_specific_denominators(self):
        summary = build_locus_binding_summary(
            self.hits,
            self.mapping,
            "Factor",
            database_name="ENCODE TFs",
            split_choice="Cancer status",
        )
        indexed = summary.set_index(["Factor", "_split_group"])
        self.assertEqual(indexed.loc[("AR", "Cancer"), "Tracks_With_Binding"], 1)
        self.assertEqual(indexed.loc[("AR", "Cancer"), "Total_Database_Tracks"], 2)
        self.assertEqual(indexed.loc[("AR", "Cancer"), "Binding Consistency (%)"], 50.0)
        self.assertEqual(indexed.loc[("AR", "Non-cancer"), "Binding Consistency (%)"], 100.0)

    def test_source_split_is_available_and_reports_each_sample_class(self):
        self.assertEqual(locus_source_columns(self.mapping), ["classification"])
        summary = build_locus_binding_summary(
            self.hits,
            self.mapping,
            "Factor",
            database_name="ENCODE TFs",
            split_choice="Source / sample class",
            source_column="classification",
        )
        self.assertEqual(set(summary["_split_group"]), {"cell line", "tissue"})

    def test_default_coordinate_and_raw_table_order_are_kept_in_source(self):
        source = (PROJECT_ROOT / "views" / "tab7_single_locus.py").read_text(encoding="utf-8")
        self.assertIn('"chr12:102,955,000-102,963,000"', source)
        self.assertGreater(source.index('st.subheader("📋 Raw Overlap Results")'), source.index("# Profile 3: Jaccard Distribution"))


if __name__ == "__main__":
    unittest.main()
