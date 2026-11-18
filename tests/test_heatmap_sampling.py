import unittest

import numpy as np
import pandas as pd

from peaksig.heatmap_sampling import subset_heatmap_matrix


class HeatmapSamplingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.matrix = pd.DataFrame(
            rng.integers(0, 2, size=(30, 1000)),
            index=[f"locus_{i}" for i in range(30)],
            columns=[f"track_{i}" for i in range(1000)],
        )
        self.matrix.iloc[0] = 0
        self.matrix.iloc[0, :4] = 1
        self.groups = pd.Series(
            ["large"] * 800 + ["small"] * 200,
            index=self.matrix.columns,
        )

    def test_filters_rows_and_caps_dimensions_without_mutating_input(self):
        original = self.matrix.copy()
        plotted, positions, columns = subset_heatmap_matrix(
            self.matrix, self.groups, min_row_overlaps=5, max_rows=10, max_columns=500
        )
        self.assertEqual(plotted.shape, (10, 500))
        self.assertNotIn("locus_0", plotted.index)
        self.assertEqual(len(positions), 10)
        self.assertEqual(columns, list(plotted.columns))
        pd.testing.assert_frame_equal(self.matrix, original)

    def test_proportional_sampling_preserves_group_ratio(self):
        plotted, _, _ = subset_heatmap_matrix(
            self.matrix, self.groups, min_row_overlaps=0, max_rows=100, max_columns=500,
            column_strategy="Preserve group ratios",
        )
        counts = self.groups.loc[plotted.columns].value_counts()
        self.assertEqual(counts["large"], 400)
        self.assertEqual(counts["small"], 100)

    def test_balanced_sampling_uses_equal_group_sizes(self):
        plotted, _, _ = subset_heatmap_matrix(
            self.matrix, self.groups, min_row_overlaps=0, max_rows=100, max_columns=300,
            column_strategy="Balance groups equally",
        )
        counts = self.groups.loc[plotted.columns].value_counts()
        self.assertEqual(counts["large"], 150)
        self.assertEqual(counts["small"], 150)


if __name__ == "__main__":
    unittest.main()
