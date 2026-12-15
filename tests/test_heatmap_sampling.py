import unittest

import numpy as np
import pandas as pd

from peaksig.heatmap_sampling import binary_overlap_counts, select_cluster_display_loci, subset_heatmap_matrix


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

    def test_cell_budget_keeps_loci_and_samples_tracks_in_display_order(self):
        ordered_rows = self.matrix.index[::-1]
        ordered_columns = list(self.matrix.columns[::2][::-1])
        counts = binary_overlap_counts(self.matrix, ordered_columns, batch_cells=1000).reindex(ordered_rows)
        expected = self.matrix.loc[ordered_rows, ordered_columns].sum(axis=1)
        pd.testing.assert_series_equal(counts, expected)
        plotted, positions, columns = subset_heatmap_matrix(
            self.matrix, self.groups, min_row_overlaps=0, max_rows=30, max_columns=500,
            row_counts=counts, ordered_columns=ordered_columns, max_cells=3000,
        )
        self.assertEqual(plotted.shape, (30, 100))
        self.assertEqual(plotted.index.tolist(), ordered_rows.tolist())
        self.assertEqual(columns, [column for column in ordered_columns if column in set(columns)])
        self.assertEqual(positions.tolist(), list(range(30)))

    def test_kmeans_display_can_assign_up_to_200000_without_refitting(self):
        matrix = pd.DataFrame(np.ones((200_005, 5), dtype=np.uint8))
        counts = matrix.sum(axis=1)
        fitted = matrix.index[:2]
        fitted_groups = np.array([1, 2])
        batch_sizes = []

        def predict_groups(batch):
            batch_sizes.append(batch.size)
            return np.full(len(batch), 2)

        loci, groups, extra = select_cluster_display_loci(
            matrix, fitted, fitted_groups, counts, min_overlaps=1, limit=200_000,
            predict_groups=predict_groups, batch_cells=100_000,
        )
        self.assertEqual((len(loci), extra), (200_000, 199_998))
        self.assertEqual(groups[0], 1)
        self.assertTrue(np.all(groups[1:] == 2))
        self.assertLessEqual(max(batch_sizes), 100_000)
        np.testing.assert_array_equal(fitted_groups, [1, 2])
        no_predictor = select_cluster_display_loci(
            matrix, fitted, fitted_groups, counts, min_overlaps=1, limit=200_000,
        )
        self.assertEqual(len(no_predictor[0]), 2)
        self.assertEqual(no_predictor[2], 0)

    def test_row_sampling_preserves_supervised_class_proportions(self):
        matrix = pd.DataFrame(
            np.vstack([
                np.tile([1] + [0] * 29, (20, 1)),
                np.tile([1, 1] + [0] * 28, (10, 1)),
                np.ones((70, 30), dtype=int),
            ]),
            index=[f"locus_{index}" for index in range(100)],
            columns=[f"track_{index}" for index in range(30)],
        )
        row_groups = ["Target"] * 20 + ["BG"] * 10 + ["NS"] * 70
        column_groups = pd.Series("TCGA", index=matrix.columns)

        plotted, positions, _ = subset_heatmap_matrix(
            matrix,
            column_groups,
            min_row_overlaps=0,
            max_rows=20,
            max_columns=30,
            row_groups=row_groups,
        )

        sampled_counts = pd.Series(np.asarray(row_groups)[positions]).value_counts()
        self.assertEqual(plotted.shape[0], 20)
        self.assertEqual(sampled_counts.to_dict(), {"NS": 14, "Target": 4, "BG": 2})
        self.assertTrue(np.all(np.diff(positions) >= 0))


if __name__ == "__main__":
    unittest.main()
