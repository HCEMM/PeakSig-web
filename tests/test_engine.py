import os
import tempfile
import unittest
from pathlib import Path

from peaksig.config import EngineConfig
from peaksig.engine import MatrixMode, PeakSigEngine, matrix_to_dense
from peaksig.exceptions import EngineExecutionError, OutputSchemaError


ENRICHMENT_HEADER = "\t".join([
    "track_id", "track_name", "query_peaks_total", "track_peaks_total",
    "global_jaccard", "fisher_pvalue", "neg_log10_fisher_pvalue", "odds_ratio", "giggle_score"
])


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.database = self.root / "fixture.bedxp2"
        self.database.write_bytes(b"fixture")

    def tearDown(self):
        self.tmp.cleanup()

    def executable(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return path

    def config(self, binary, matrix_binary=None):
        return EngineConfig(
            binary=binary,
            matrix_binary=matrix_binary or binary,
            database_dir=self.root,
            timeout_seconds=2,
            max_upload_bytes=1024,
            max_intervals=10,
        )

    def test_parses_and_validates_enrichment_output(self):
        binary = self.executable("enrichment", f"printf '{ENRICHMENT_HEADER}\\n0\\ttrack\\t1\\t2\\t0.5\\t0.1\\t1\\t2\\t2\\n'")
        result = PeakSigEngine(self.config(binary)).enrichment(self.database, b"chr1\t0\t2\n")
        self.assertEqual(result.table.loc[0, "track_name"], "track")
        self.assertEqual(result.run.validation.interval_count, 1)
        self.assertGreaterEqual(result.run.elapsed_seconds, 0)

    def test_numeric_chromosomes_are_prefixed_before_engine_execution(self):
        binary = self.executable(
            "numeric-chromosomes",
            f"grep -q '^chr1' \"$2\" || exit 9\nprintf '{ENRICHMENT_HEADER}\\n0\\ttrack\\t1\\t2\\t0.5\\t0.1\\t1\\t2\\t2\\n'",
        )
        result = PeakSigEngine(self.config(binary)).enrichment(self.database, b"1\t0\t2\n")
        self.assertEqual(result.run.validation.interval_count, 1)

    def test_reports_exit_diagnostics(self):
        binary = self.executable("failure", "echo 'bad database' >&2\nexit 7\n")
        with self.assertRaisesRegex(EngineExecutionError, "bad database"):
            PeakSigEngine(self.config(binary)).enrichment(self.database, b"chr1\t0\t2\n")

    def test_rejects_incomplete_schema(self):
        binary = self.executable("bad-schema", "printf 'track_id\\n0\\n'")
        with self.assertRaises(OutputSchemaError):
            PeakSigEngine(self.config(binary)).enrichment(self.database, b"chr1\t0\t2\n")

    def test_matrix_preserves_orientation_and_mode(self):
        body = """\nprintf 'row_id\\tcol_id\\tscore\\n0\\t1\\t0.5\\n' > "$4"
printf 'row_id\\tname\\n0\\tchr1:0-2\\n' > "$5"
printf 'col_id\\ttrack_name\\n0\\tA\\n1\\tB\\n' > "$6"
"""
        matrix_binary = self.executable("matrix", body)
        engine = PeakSigEngine(self.config(matrix_binary, matrix_binary))
        result = engine.matrix(self.database, b"chr1\t0\t2\n", MatrixMode.JACCARD)
        dense = matrix_to_dense(result)
        self.assertEqual(result.run.command[3], "jaccard")
        self.assertEqual(list(dense.index), ["chr1:0-2"])
        self.assertEqual(list(dense.columns), ["A", "B"])
        self.assertEqual(dense.loc["chr1:0-2", "B"], 0.5)


    def test_matrix_requests_optional_track_stats(self):
        body = """\
test "$7" = "--include-track-stats" || exit 9
printf 'row_id\\tcol_id\\tscore\\n0\\t0\\t1\\n' > "$4"
printf 'row_id\\tname\\n0\\tchr1:0-2\\n' > "$5"
printf 'col_id\\ttrack_name\\ttrack_bins_total\\tis_candidate\\n0\\tA\\t100\\t1\\n1\\tB\\t200\\t0\\n' > "$6"
"""
        matrix_binary = self.executable("matrix-with-track-stats", body)
        engine = PeakSigEngine(self.config(matrix_binary, matrix_binary))
        result = engine.matrix(self.database, b"chr1\t0\t2\n", include_track_stats=True)
        self.assertEqual(result.columns["track_bins_total"].tolist(), [100, 200])
        self.assertEqual(result.columns["is_candidate"].tolist(), [1, 0])


if __name__ == "__main__":
    unittest.main()
