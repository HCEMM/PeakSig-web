import unittest
from pathlib import Path

import pandas as pd

from utils import merge_track_metadata


class MetadataMergeTests(unittest.TestCase):
    def test_missing_track_identifiers_does_not_crash_or_guess(self):
        results = pd.DataFrame(
            {"track_id": [7], "track_name": ["GSM1_peaks.narrowPeak"], "giggle_score": [2.5]}
        )
        legacy_metadata = pd.DataFrame(
            {"cistrome_label": ["FOXA1"], "biotype": ["Primary tissue"]}
        )
        merged = merge_track_metadata(results, legacy_metadata)
        pd.testing.assert_frame_equal(merged, results)
        self.assertEqual(merged.attrs["peaksig_metadata_join"], "unavailable")

    def test_track_id_join_preserves_result_rows(self):
        results = pd.DataFrame(
            {"track_id": [1, 2], "track_name": ["A", "B"], "giggle_score": [4.0, 3.0]}
        )
        metadata = pd.DataFrame({"track_id": [1], "Factor": ["FOXA1"]})
        merged = merge_track_metadata(results, metadata)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged.loc[0, "Factor"], "FOXA1")
        self.assertTrue(pd.isna(merged.loc[1, "Factor"]))

    def test_indexed_enrichment_round_trip_has_one_track_id_column(self):
        indexed_results = pd.DataFrame(
            {
                "track_name": ["A", "B"],
                "giggle_score": [4.0, 3.0],
            },
            index=pd.Index([1, 2], name="track_id"),
        )
        metadata = pd.DataFrame(
            {
                "track_id": [1, 2],
                "track_name": ["A", "B"],
                "Factor": ["ASCL1", "INSM1"],
            }
        )

        merged = merge_track_metadata(indexed_results.reset_index(), metadata).set_index("track_id")
        result_table = merged.reset_index()

        self.assertEqual(result_table.columns.tolist().count("track_id"), 1)
        self.assertEqual(result_table["Factor"].tolist(), ["ASCL1", "INSM1"])

    def test_normalized_track_name_join(self):
        results = pd.DataFrame(
            {"track_id": [1], "track_name": ["GSM1_peaks.narrowPeak"], "giggle_score": [4.0]}
        )
        metadata = pd.DataFrame({"track_name": ["GSM1_peaks.bed.gz"], "tissue": ["Prostate"]})
        merged = merge_track_metadata(results, metadata)
        self.assertEqual(merged.loc[0, "tissue"], "Prostate")
        self.assertEqual(merged.attrs["peaksig_metadata_join"], "track_name")

    def test_cistrome_accession_join_ignores_local_track_id_and_filename_suffix(self):
        results = pd.DataFrame(
            {
                "track_id": [12],
                "track_name": ["GSM2104436_sort_peaks.narrowPeak"],
                "giggle_score": [8.0],
            }
        )
        metadata = pd.DataFrame(
            {
                "track_id": [98765],
                "track_name": ["GSM2104436"],
                "Factor": ["MBD3"],
                "broad_organ": ["Other"],
                "classification": ["cell line"],
                "cancer": ["cancer"],
            }
        )
        merged = merge_track_metadata(results, metadata)
        self.assertEqual(merged.loc[0, "track_id"], 12)
        self.assertEqual(merged.loc[0, "Factor"], "MBD3")
        self.assertEqual(merged.loc[0, "classification"], "cell line")
        self.assertEqual(merged.loc[0, "cancer"], "cancer")

    def test_epigenetic_context_marker_discovery_uses_accession_metadata_join(self):
        source = Path("views/tab8_gwas.py").read_text(encoding="utf-8")

        self.assertIn(
            "df_math = merge_track_metadata(df_math.reset_index(), m_df)",
            source,
        )
        self.assertIn(
            "df_math_s2 = merge_track_metadata(df_math_s2.reset_index(), m_df_s2)",
            source,
        )
        self.assertNotIn("pd.merge(df_math, m_df, on='track_id'", source)
        self.assertNotIn("pd.merge(df_math_s2, m_df_s2, on='track_id'", source)


if __name__ == "__main__":
    unittest.main()
