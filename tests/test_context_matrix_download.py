import io
import unittest
import zipfile

import pandas as pd

from views.tab8_gwas import (
    build_context_matrix_annotations,
    build_context_matrix_download_bundle,
)


class ContextMatrixDownloadTests(unittest.TestCase):
    def setUp(self):
        self.matrix = pd.DataFrame(
            {
                "ENCFF_A": [1, 0],
                "ENCFF_B.bed.gz": [0, 1],
            },
            index=["chr1:10-20", "chr2:30-40"],
            dtype="uint8",
        )
        self.metadata = pd.DataFrame(
            {
                "track_id": [10, 11],
                "track_name": ["ENCFF_A", "ENCFF_B"],
                "Factor": ["H3K27ac", "H3K4me3"],
                "Ontology": ["lung cell", "neural cell"],
                "classification": ["primary", "cell line"],
                "cell_slims": ["epithelial cell", "neural cell;cancer cell"],
                "cancer": ["no", "cancer"],
                "Sample_info": ["sample A", "sample B"],
            }
        )

    def test_annotations_follow_matrix_column_order_and_keep_encode_fields(self):
        annotations = build_context_matrix_annotations(self.matrix.columns, self.metadata)

        self.assertEqual(
            annotations["track_name"].tolist(),
            ["ENCFF_A", "ENCFF_B.bed.gz"],
        )
        self.assertEqual(annotations["matrix_column_index"].tolist(), [0, 1])
        self.assertTrue(annotations["annotation_matched"].all())
        for column in ("Ontology", "classification", "cell_slims", "cancer", "Sample_info"):
            self.assertIn(column, annotations.columns)

    def test_zip_contains_matrix_annotations_and_readme(self):
        bundle, matched_count = build_context_matrix_download_bundle(
            self.matrix,
            self.metadata,
            "ENCODE Histone",
            (3, 4),
            True,
            0.95,
            sampling_notice="Randomly subsampled 2 of 5 input interval rows (seed 42).",
        )

        self.assertEqual(matched_count, 2)
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"overlap_matrix.tsv", "sample_annotations.tsv", "README.txt"},
            )
            matrix = pd.read_csv(archive.open("overlap_matrix.tsv"), sep="\t", index_col=0)
            annotations = pd.read_csv(archive.open("sample_annotations.tsv"), sep="\t")
            readme = archive.read("README.txt").decode("utf-8")

        expected_matrix = self.matrix.copy()
        expected_matrix.index.name = "locus_id"
        pd.testing.assert_frame_equal(matrix, expected_matrix, check_dtype=False)
        self.assertEqual(annotations["matrix_column_index"].tolist(), [0, 1])
        self.assertIn("Full matrix before sparsity filtering: 3 loci x 4 tracks", readme)
        self.assertIn("Randomly subsampled 2 of 5 input interval rows (seed 42).", readme)
        self.assertIn("cell_slims", readme)


if __name__ == "__main__":
    unittest.main()
