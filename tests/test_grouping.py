import unittest
from unittest.mock import patch

import pandas as pd
import plotly.express as px

from peaksig.ui_grouping import (
    add_bordered_boxplot_points,
    available_grouping_columns,
    categorical_plot_height,
    count_grouping_values,
    filter_boxplot_rows,
    find_column,
    is_single_observation_reference,
)


class GroupingMetadataTests(unittest.TestCase):
    def test_categorical_plot_height_is_compact_for_few_rows_and_capped_for_many(self):
        self.assertEqual(categorical_plot_height(1), 300)
        self.assertEqual(categorical_plot_height(3), 300)
        self.assertGreater(categorical_plot_height(10), categorical_plot_height(3))
        self.assertEqual(categorical_plot_height(100), 1000)
        self.assertGreater(
            categorical_plot_height(6, split=True, has_legend=True),
            categorical_plot_height(6),
        )

    def test_cistrome_annotations_are_available_for_detailed_grouping(self):
        frame = pd.DataFrame(
            {
                "Factor": ["AR", "FOXA1"],
                "Ontology": ["LNCaP", "LNCaP"],
                "broad_tissue": ["Male Reproductive", "Male Reproductive"],
                "tissue": ["Prostate", "Prostate"],
                "biotype": ["Cancer cell line", "Cancer cell line"],
            }
        )
        self.assertEqual(find_column(frame, "factor"), "Factor")
        self.assertEqual(
            available_grouping_columns(frame),
            ["broad_tissue", "Ontology", "tissue", "biotype"],
        )

    def test_empty_annotation_columns_are_not_offered(self):
        frame = pd.DataFrame({"Factor": ["AR"], "Ontology": [None], "tissue": ["Unknown"]})
        self.assertEqual(available_grouping_columns(frame), [])

    def test_nci60_tissue_hierarchy_is_available_for_grouping(self):
        frame = pd.DataFrame(
            {
                "Factor": ["H3K27ac", "H3K4me3"],
                "Ontology": ["A549", "A549"],
                "tissues": ["lung", "lung"],
                "OncoTree1": ["Lung", "Lung"],
                "OncoTree2": ["Non-Small Cell Lung Cancer (NSCLC)"] * 2,
                "OncoTree3": ["NA", "NA"],
            }
        )
        self.assertEqual(
            available_grouping_columns(frame),
            ["tissues", "OncoTree1", "OncoTree2", "Ontology"],
        )

    def test_sclc_subtype_is_available_for_grouping(self):
        frame = pd.DataFrame(
            {
                "Factor": ["H3K27ac", "H3K27ac"],
                "Ontology": ["DMS79", "H1048"],
                "Organ": ["Lung", "Lung"],
                "Subtype": ["ASCL1+", "POU2F3+"],
            }
        )
        self.assertEqual(
            available_grouping_columns(frame),
            ["Organ", "Subtype", "Ontology"],
        )

    def test_sclc_group_count_uses_subtypes_after_factor_filter(self):
        frame = pd.DataFrame(
            {
                "Factor": ["H3K27ac"] * 5 + ["H3K4me3"],
                "Subtype": ["ASCL1+", "ASCL1+", "NEUROD1+", "POU2F3+", "YAP1+", "Other"],
            }
        )
        self.assertEqual(
            count_grouping_values([frame], "Subtype", factor_value="H3K27ac"),
            4,
        )

    def test_catlas_and_fetal_lung_are_single_observation_references(self):
        self.assertTrue(is_single_observation_reference("CATlas Human Enhancer"))
        self.assertTrue(is_single_observation_reference(" Fetal   Lung "))
        self.assertFalse(is_single_observation_reference("ENCODE ATAC (ENCODE only)"))
        self.assertFalse(is_single_observation_reference("Adult Lung Atlas"))

    def test_single_observation_enrichment_uses_bars(self):
        frame = pd.DataFrame(
            {
                "Factor": ["Alveolar_Type_1", "Alveolar_Type_2"],
                "giggle_score": [120.0, 85.0],
                "track_name": ["Alveolar_Type_1", "Alveolar_Type_2"],
            }
        )
        with patch("peaksig.ui_grouping.st.session_state.get", side_effect=lambda key, default=None: default):
            figure = add_bordered_boxplot_points(
                px.box(frame, x="giggle_score", y="Factor", points=False),
                frame,
                x="giggle_score",
                y="Factor",
                category_order=["Alveolar_Type_1", "Alveolar_Type_2"],
                force_bar=True,
            )

        self.assertTrue(figure.data)
        self.assertTrue(all(trace.type == "bar" for trace in figure.data))
        self.assertFalse(figure.layout.showlegend)

    def test_boxplot_row_threshold_counts_before_encode_split(self):
        frame = pd.DataFrame(
            {
                "Factor": ["Keep"] * 6 + ["Drop"] * 4,
                "giggle_score": list(range(10)),
                "cancer": ["cancer"] * 3 + ["no"] * 3 + ["cancer"] * 2 + ["no"] * 2,
            }
        )
        filtered = filter_boxplot_rows(frame, "Factor", 5)
        self.assertEqual(filtered["Factor"].unique().tolist(), ["Keep"])
        self.assertEqual(len(filtered), 6)

        settings = {
            "enrichment_box_show_points": False,
            "enrichment_box_point_colors": "Metadata colors",
            "enrichment_box_layer": "Background",
            "enrichment_box_outliers": "Include outliers",
            "enrichment_box_axis_scale": "Linear",
            "enrichment_box_split": "Cancer status",
            "enrichment_box_min_row_n": 5,
            "enrichment_box_min_group_n": 3,
        }
        with patch("peaksig.ui_grouping.st.session_state", settings):
            figure = add_bordered_boxplot_points(
                px.box(frame, x="giggle_score", y="Factor", points=False),
                frame,
                x="giggle_score",
                y="Factor",
                category_order=["Keep", "Drop"],
            )

        plotted_rows = {
            value
            for trace in figure.data
            if trace.type == "box"
            for value in trace.y
        }
        self.assertEqual(plotted_rows, {"Keep"})
        self.assertEqual({trace.name for trace in figure.data if trace.type == "box"}, {"Cancer", "Non-cancer"})
        self.assertNotIn("Drop", list(figure.layout.yaxis.categoryarray or []))

    def test_namespaced_row_threshold_removes_single_observation_rows(self):
        frame = pd.DataFrame(
            {
                "Factor": ["AR", "FOXA1"],
                "giggle_score": [12.0, 8.0],
            }
        )
        settings = {
            "workflow_boxplot_min_row_n": 2,
            "workflow_boxplot_show_points": True,
        }
        with patch("peaksig.ui_grouping.st.session_state", settings):
            figure = add_bordered_boxplot_points(
                px.box(frame, x="giggle_score", y="Factor", points=False),
                frame,
                x="giggle_score",
                y="Factor",
                settings_key_prefix="workflow_boxplot",
            )

        self.assertEqual(len(figure.data), 0)
        self.assertIn("at least 2 samples", figure.layout.annotations[0].text)

    def test_encode_boxplot_points_use_cancer_specific_borders(self):
        frame = pd.DataFrame(
            {
                "Factor": ["AR", "AR", "FOXA1"],
                "Log2OR": [1.2, 1.8, 0.7],
                "cancer": ["cancer", "no", "no"],
                "classification": ["cell line", "primary cell", "tissue"],
            }
        )
        figure = px.box(frame, x="Log2OR", y="Factor", points=False)
        with patch("peaksig.ui_grouping.st.session_state.get", side_effect=lambda key, default=None: default):
            figure = add_bordered_boxplot_points(figure, frame, x="Log2OR", y="Factor")
        styled_traces = [trace for trace in figure.data if " · " in trace.name]
        border_colors = {
            trace.name.rsplit(" · ", 1)[1]: trace.marker.line.color
            for trace in styled_traces
        }
        fill_colors = {
            trace.name.rsplit(" · ", 1)[0]: trace.marker.color
            for trace in styled_traces
        }
        self.assertEqual(border_colors, {"Cancer": "#8B0000", "Non-cancer": "#000000"})
        self.assertEqual(set(fill_colors), {"cell line", "primary cell", "tissue"})
        self.assertEqual(len(set(fill_colors.values())), 3)
        self.assertEqual(sum(len(trace.x) for trace in styled_traces), len(frame))

    def test_split_boxes_align_points_add_significant_bracket_and_safe_giggle_log(self):
        frame = pd.DataFrame(
            {
                "Factor": ["AR"] * 10 + ["H2AK9ac"] * 5,
                "giggle_score": [-5, -1, 0, 1, 2, 100, 110, 120, 130, 140, 2, 3, 4, 5, 6],
                "cancer": ["no"] * 5 + ["cancer"] * 5 + ["no"] * 5,
                "classification": ["cell line"] * 15,
            }
        )
        settings = {
            "enrichment_box_show_points": True,
            "enrichment_box_point_colors": "Metadata colors",
            "enrichment_box_layer": "Background",
            "enrichment_box_outliers": "Include outliers",
            "enrichment_box_axis_scale": "Log (positive values only)",
            "enrichment_box_split": "Cancer status",
            "enrichment_box_min_group_n": 5,
        }
        with patch("peaksig.ui_grouping.st.session_state", settings):
            figure = add_bordered_boxplot_points(
                px.box(frame, x="giggle_score", y="Factor"),
                frame,
                x="giggle_score",
                y="Factor",
                category_order=["AR", "H2AK9ac"],
            )

        self.assertEqual(figure.layout.xaxis.type, "log")
        self.assertEqual(figure.layout.xaxis.title.text, "log [ giggle_score + 1 ]")
        self.assertTrue(all(min(trace.x) >= 1 for trace in figure.data if trace.type == "box" and len(trace.x)))
        self.assertTrue(any(trace.offsetgroup == "Cancer" for trace in figure.data))
        split_box_fills = {trace.name: trace.fillcolor for trace in figure.data[-2:]}
        self.assertEqual(split_box_fills["Cancer"], "rgba(139,0,0,0.50)")
        self.assertEqual(split_box_fills["Non-cancer"], "rgba(0,0,0,0.50)")
        self.assertTrue(any(str(annotation.text).startswith("p=") for annotation in figure.layout.annotations))
        self.assertEqual(
            {annotation.y for annotation in figure.layout.annotations if str(annotation.text).startswith("p=")},
            {"AR"},
        )
        bracket_shapes = [shape for shape in figure.layout.shapes if shape.line.color == "#7F1D1D"]
        self.assertTrue(all(shape.y0 == "AR" and shape.y1 == "AR" for shape in bracket_shapes))
        self.assertGreaterEqual(len(figure.layout.shapes), 3)
        self.assertEqual(figure.layout.boxgap, 0.28)
        self.assertEqual(figure.layout.boxgroupgap, 0.06)
        row_guides = [
            shape for shape in figure.layout.shapes
            if shape.line.color == "rgba(65,65,65,0.38)"
        ]
        self.assertEqual(len(row_guides), 1)
        self.assertEqual(row_guides[0].line.width, 1.25)


if __name__ == "__main__":
    unittest.main()
