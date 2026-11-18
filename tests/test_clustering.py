import unittest

import numpy as np

from peaksig.clustering import finite_correlation_sample_order


class CorrelationSampleOrderingTests(unittest.TestCase):
    def test_constant_sample_is_retained_without_nonfinite_distance_error(self):
        values = np.array(
            [
                [1.0, 4.0, 7.0],
                [2.0, 3.0, 7.0],
                [3.0, 2.0, 7.0],
                [4.0, 1.0, 7.0],
            ]
        )

        order, unclustered = finite_correlation_sample_order(values)

        self.assertEqual(sorted(order), [0, 1, 2])
        self.assertEqual(unclustered, [2])
        self.assertEqual(order[-1], 2)

    def test_missing_values_are_imputed_only_for_sample_ordering(self):
        values = np.array(
            [
                [1.0, 4.0, np.nan],
                [2.0, np.nan, np.nan],
                [3.0, 2.0, np.nan],
                [4.0, 1.0, np.nan],
            ]
        )
        original = values.copy()

        order, unclustered = finite_correlation_sample_order(values)

        self.assertEqual(sorted(order), [0, 1, 2])
        self.assertEqual(unclustered, [2])
        np.testing.assert_equal(values, original)

    def test_single_sample_needs_no_linkage(self):
        order, unclustered = finite_correlation_sample_order([[1.0], [1.0]])
        self.assertEqual(order, [0])
        self.assertEqual(unclustered, [])


if __name__ == "__main__":
    unittest.main()
