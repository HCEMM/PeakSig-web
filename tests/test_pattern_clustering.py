import unittest
from unittest.mock import patch

import numpy as np
from sklearn.cluster import KMeans

from peaksig.pattern_clustering import _assign_matches, cluster_patterns


class PatternClusteringTests(unittest.TestCase):
    def test_cap_uses_most_frequent_unique_patterns_and_retains_all_eligible_peaks(self):
        x = np.repeat([
            [1, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [1, 1, 0, 1], [0, 0, 0, 1],
            [0, 0, 0, 0],
        ], [10, 9, 2, 1, 1, 1], axis=0)
        result = cluster_patterns(x, min_active=1, max_active=3, max_patterns=2, k=2)
        np.testing.assert_array_equal(result.occurrences[result.fit_ids], [10, 9])
        self.assertEqual(len(result.peak_positions), 23)
        self.assertEqual(result.status[result.peak_patterns[19]], "ambiguous")
        self.assertEqual(result.cluster[result.peak_patterns[20]], 0)
        self.assertEqual(result.status[result.peak_patterns[21]], "matched")
        self.assertEqual(result.cluster[result.peak_patterns[21]], result.cluster[result.peak_patterns[0]])
        self.assertEqual(result.status[result.peak_patterns[22]], "weak match")
        profile = result.prototype_profiles().loc[result.cluster[result.peak_patterns[0]]].to_numpy()
        np.testing.assert_allclose(profile, [1, 1, 0, 1 / 11])

    def test_jaccard_margin_compares_different_clusters_and_rejects_near_ties(self):
        query = np.array([[1, 1, 0, 0, 0]], dtype=np.uint8)
        refs = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 1, 1, 1, 0]], dtype=np.uint8)
        args = (np.packbits(query, axis=1), 5, np.array([0]), refs)
        labels, status, best, second = _assign_matches(
            *args, np.array([1, 1, 2]), minimum=0.5, margin=0.05,
        )
        np.testing.assert_allclose([best[0], second[0]], [2 / 3, 0.5])
        self.assertEqual((labels[0], status[0]), (1, "matched"))
        labels, status, _, _ = _assign_matches(*args, np.array([1, 1, 2]), minimum=0.5, margin=0.2)
        self.assertEqual((labels[0], status[0]), (0, "ambiguous"))
        labels, status, _, _ = _assign_matches(*args, np.array([1, 2, 2]), minimum=0.5, margin=0)
        self.assertEqual((labels[0], status[0]), (0, "ambiguous"))

    def test_kmeans_uses_occurrences_as_weights_and_does_not_run_pca(self):
        patterns = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 0]])
        x = np.repeat(patterns, [20, 10, 4, 2], axis=0)
        with patch("peaksig.pattern_clustering.PCA", side_effect=AssertionError("K-means cannot use PCA")):
            result = cluster_patterns(x, min_active=1, max_active=3, max_patterns=4, k=2, seed=13)
        fitted = result.binary(result.fit_ids)
        expected = KMeans(n_clusters=2, random_state=13, n_init=25).fit_predict(
            fitted.astype(float), sample_weight=result.occurrences[result.fit_ids]
        )
        actual = result.cluster[result.fit_ids]
        np.testing.assert_array_equal(actual[:, None] == actual, expected[:, None] == expected)

    def test_tree_can_fit_patterns_and_assign_omitted_rows(self):
        x = np.repeat([[1, 1, 0], [0, 1, 1], [0, 1, 0]], [12, 10, 1], axis=0)
        result = cluster_patterns(
            x, min_active=1, max_active=3, max_patterns=2, method="dtc",
            min_size=1, deep_split=0,
        )
        self.assertEqual(len(result.peak_patterns), 23)
        self.assertEqual(result.status[result.peak_patterns[-1]], "ambiguous")
        self.assertEqual(result.cluster[result.peak_patterns[-1]], 0)

    def test_tied_pattern_frequency_has_stable_fit_order_and_single_pattern_is_supported(self):
        a = np.array([[1, 0], [0, 1], [1, 1]])
        first = cluster_patterns(a, min_active=1, max_active=2, max_patterns=1)
        second = cluster_patterns(a[::-1], min_active=1, max_active=2, max_patterns=1)
        np.testing.assert_array_equal(first.binary(first.fit_ids), second.binary(second.fit_ids))
        self.assertEqual(np.count_nonzero(first.status == "fitted"), 1)
