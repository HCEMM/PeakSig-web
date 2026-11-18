import unittest

from peaksig.exceptions import InputValidationError
from peaksig.validation import validate_bed_bytes


class BedValidationTests(unittest.TestCase):
    def test_reports_without_modifying_valid_intervals(self):
        report = validate_bed_bytes(b"chr2\t5\t10\nchr1\t1\t4\nchr1\t1\t4\nchr1\t3\t8\n")
        self.assertEqual(report.interval_count, 4)
        self.assertEqual(report.duplicate_count, 1)
        self.assertFalse(report.is_sorted)
        self.assertTrue(report.has_overlaps)

    def test_accepts_comments_and_extra_columns(self):
        report = validate_bed_bytes(b"# source\ntrack name=x\nchr1\t0\t1\tvariant\n")
        self.assertEqual(report.interval_count, 1)
        self.assertEqual(report.comment_count, 2)

    def test_rejects_invalid_coordinate_order(self):
        with self.assertRaisesRegex(InputValidationError, "end > start"):
            validate_bed_bytes(b"chr1\t10\t10\n")

    def test_requires_tabs(self):
        with self.assertRaisesRegex(InputValidationError, "tab-separated"):
            validate_bed_bytes(b"chr1 0 10\n")

    def test_enforces_size_and_interval_limits(self):
        with self.assertRaisesRegex(InputValidationError, "byte limit"):
            validate_bed_bytes(b"chr1\t0\t1\n", max_bytes=4)
        with self.assertRaisesRegex(InputValidationError, "interval limit"):
            validate_bed_bytes(b"chr1\t0\t1\nchr1\t2\t3\n", max_intervals=1)


if __name__ == "__main__":
    unittest.main()
