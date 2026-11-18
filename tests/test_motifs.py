import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from peaksig.motif_plotting import make_motif_heatmap, make_variant_categorical_heatmap
from peaksig.motifs import (
    MotifAnalysisError,
    Region,
    ensure_minimum_region_width,
    expand_regions,
    generate_gc_length_matched_background,
    load_motif_catalog,
    motif_fraction_matrix,
    parse_bed_bytes,
    parse_variants,
    regions_from_ids,
    run_binary_motif_enrichment,
    run_score_motif_enrichment,
    scan_regions,
    score_variants,
)


MOTIFS = """>TEST1\tForwardFactor
A  [ 20  20   0   0 ]
C  [  0   0  20   0 ]
G  [  0   0   0  20 ]
T  [  0   0   0   0 ]
>TEST2\tGFactor
A  [  0   0   0   0 ]
C  [  0   0   0   0 ]
G  [ 20  20  20  20 ]
T  [  0   0   0   0 ]
"""


class MotifBackendTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.motif_file = root / "motifs.jaspar"
        self.motif_file.write_text(MOTIFS)
        # Forward AACG at 3, its reverse complement CGTT at 18, and a
        # one-base-away AACG candidate (AATG) at 43.
        sequence = "TTTAACGTTT" + "ACGTACGT" + "CGTTAAAAAA" + "TGCATGCATG" + "AATG" + "ACGT" * 300
        self.fasta = root / "test.fa"
        self.fasta.write_text(">chr1\n" + sequence + "\n")
        pysam.faidx(str(self.fasta))

    def tearDown(self):
        self.tempdir.cleanup()

    def test_catalog_preserves_factor_and_matrix_id(self):
        catalog = load_motif_catalog(str(self.motif_file))
        self.assertEqual(list(catalog["motif_id"]), ["TEST1", "TEST2"])
        self.assertIn("ForwardFactor", catalog.iloc[0]["label"])
        self.assertIn("TEST1", catalog.iloc[0]["label"])

    def test_coordinate_parsers_are_explicit(self):
        regions = regions_from_ids(["chr1:3-7"])
        self.assertEqual((regions[0].start, regions[0].end), (3, 7))
        bed = parse_bed_bytes(b"chr1\t3\t7\tnamed\n")
        self.assertEqual(bed[0].region_id, "named")
        unnamed = parse_bed_bytes(b"chr1\t3\t7\t.\nchr1\t3\t7\t.\n")
        self.assertEqual([region.region_id for region in unnamed], ["chr1:3-7", "chr1:3-7#2"])
        expanded = expand_regions([Region("edge", "chr1", 3, 7)], 5)
        self.assertEqual((expanded[0].start, expanded[0].end, expanded[0].region_id), (0, 12, "edge"))
        centered = ensure_minimum_region_width(
            [Region("snv", "chr1", 100, 101), Region("peak", "chr1", 200, 360)], 100
        )
        self.assertEqual((centered[0].start, centered[0].end, centered[0].length), (50, 150, 100))
        self.assertEqual(centered[1], Region("peak", "chr1", 200, 360))
        at_edge = ensure_minimum_region_width([Region("edge", "chr1", 1, 2)], 100)[0]
        self.assertEqual((at_edge.start, at_edge.end), (0, 100))
        vcf = parse_variants(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\nchr1\t4\tv1\tA\tT\n", "x.vcf")
        tsv = parse_variants(b"chr1\t3\tA\tT\tv1\n", "x.tsv")
        self.assertEqual(vcf.iloc[0]["position_0based"], 3)
        self.assertEqual(tsv.iloc[0]["position_0based"], 3)

    def test_occurrence_detects_forward_and_reverse_strands(self):
        regions = [
            Region("forward", "chr1", 0, 10),
            Region("reverse", "chr1", 15, 28),
            Region("negative", "chr1", 30, 40),
        ]
        result = scan_regions(
            regions,
            ["TEST1", "TEST2"],
            str(self.fasta),
            motif_file=str(self.motif_file),
            threshold_fraction=0.85,
        )
        self.assertEqual(result.binary.loc["forward", "TEST1"], 1)
        self.assertEqual(result.binary.loc["reverse", "TEST1"], 1)
        strands = set(result.positions[result.positions["motif_id"] == "TEST1"]["strand"])
        self.assertEqual(strands, {"+", "-"})
        self.assertGreaterEqual(result.counts.loc["forward", "TEST1"], 1)
        self.assertGreater(result.scores.loc["forward", "TEST1"], result.scores.loc["negative", "TEST1"])
        self.assertEqual(result.settings["threshold_mode"], "normalized fixed threshold")

    def test_single_motif_scan_is_supported(self):
        result = scan_regions(
            [Region("forward", "chr1", 0, 10)],
            ["TEST1"],
            str(self.fasta),
            motif_file=str(self.motif_file),
            threshold_fraction=0.85,
        )
        self.assertEqual(list(result.binary.columns), ["TEST1"])
        self.assertEqual(result.binary.loc["forward", "TEST1"], 1)

    def test_motif_specific_fpr_threshold_path_supports_current_xxhash(self):
        regions = [Region("forward", "chr1", 0, 10), Region("negative", "chr1", 30, 40)]
        result = scan_regions(
            regions,
            ["TEST1", "TEST2"],
            str(self.fasta),
            motif_file=str(self.motif_file),
            fpr=0.05,
            gc_matched=False,
            background_n=500,
            random_seed=4,
        )
        self.assertEqual(result.settings["threshold_mode"], "motif-specific FPR")
        self.assertEqual(list(result.thresholds["motif_id"]), ["TEST1", "TEST2"])
        self.assertTrue(np.isfinite(result.thresholds["raw_score_threshold"]).all())

    def test_intervals_shorter_than_selected_motifs_do_not_reach_compiled_scanner(self):
        result = scan_regions(
            [Region("snv", "chr1", 3, 5)],
            ["TEST1", "TEST2"],
            str(self.fasta),
            motif_file=str(self.motif_file),
        )
        self.assertEqual(result.binary.loc["snv"].sum(), 0)
        self.assertTrue(result.scores.loc["snv"].isna().all())
        self.assertEqual(result.settings["too_short_regions"], ["snv"])
        self.assertTrue(result.thresholds.empty)

    def test_matched_background_is_reproducible_and_length_matched(self):
        targets = [Region("target", "chr1", 3, 7)]
        first, quality1 = generate_gc_length_matched_background(
            targets, str(self.fasta), ratio=2, random_seed=9, max_attempts=20
        )
        second, quality2 = generate_gc_length_matched_background(
            targets, str(self.fasta), ratio=2, random_seed=9, max_attempts=20
        )
        self.assertEqual(first, second)
        self.assertTrue(all(region.length == 4 for region in first))
        pd.testing.assert_frame_equal(quality1, quality2)
        self.assertTrue(all(not (region.chrom == "chr1" and region.start < 7 and region.end > 3) for region in first))

    def test_variant_gain_loss_reverse_strand_boundaries_and_ref_validation(self):
        variants = pd.DataFrame(
            [
                {"variant_id": "forward_loss", "chrom": "chr1", "position_0based": 3, "position_1based": 4, "ref": "A", "alt": "T"},
                {"variant_id": "reverse_loss", "chrom": "chr1", "position_0based": 18, "position_1based": 19, "ref": "C", "alt": "A"},
                {"variant_id": "forward_gain", "chrom": "chr1", "position_0based": 40, "position_1based": 41, "ref": "T", "alt": "C"},
                {"variant_id": "boundary", "chrom": "chr1", "position_0based": 0, "position_1based": 1, "ref": "T", "alt": "C"},
                {"variant_id": "bad_ref", "chrom": "chr1", "position_0based": 1, "position_1based": 2, "ref": "A", "alt": "C"},
            ]
        )
        result = score_variants(
            variants,
            ["TEST1", "TEST2"],
            str(self.fasta),
            motif_file=str(self.motif_file),
            threshold_fraction=0.85,
            flank=8,
        )
        effects = result.scores.set_index(["variant_id", "motif_id"])
        self.assertEqual(effects.loc[("forward_loss", "TEST1"), "effect"], "loss")
        self.assertEqual(effects.loc[("reverse_loss", "TEST1"), "effect"], "loss")
        self.assertEqual(effects.loc[("forward_gain", "TEST1"), "effect"], "gain")
        self.assertLess(effects.loc[("forward_loss", "TEST1"), "delta_score"], 0)
        self.assertGreater(effects.loc[("forward_gain", "TEST1"), "delta_score"], 0)
        self.assertIn("bad_ref", " ".join(result.settings["invalid_variants"]))
        self.assertIn("boundary", result.paired_matrix.index)

    def test_single_motif_variant_scoring_is_supported(self):
        variants = pd.DataFrame([
            {
                "variant_id": "forward_loss",
                "chrom": "chr1",
                "position_0based": 3,
                "position_1based": 4,
                "ref": "A",
                "alt": "T",
            }
        ])
        result = score_variants(
            variants,
            ["TEST1"],
            str(self.fasta),
            motif_file=str(self.motif_file),
            threshold_fraction=0.85,
            flank=8,
        )
        self.assertEqual(result.scores["motif_id"].unique().tolist(), ["TEST1"])


class MotifStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.binary = pd.DataFrame(
            {"M1": [1, 1, 1, 0, 0, 0, 0, 0], "M2": [0, 0, 0, 0, 1, 1, 1, 1]},
            index=[f"r{i}" for i in range(8)],
        )
        self.groups = pd.Series(["A"] * 4 + ["B"] * 4, index=self.binary.index)

    def test_fisher_odds_fdr_and_empty_comparison(self):
        result = run_binary_motif_enrichment(self.binary, self.groups, [("A vs B", ["A"], ["B"])])
        m1 = result.set_index("motif_id").loc["M1"]
        self.assertEqual(m1["target_positive"], 3)
        self.assertEqual(m1["control_positive"], 0)
        self.assertGreater(m1["log2_odds_ratio_corrected"], 0)
        self.assertTrue(result["fdr"].between(0, 1).all())
        empty = run_binary_motif_enrichment(self.binary, self.groups, [("missing", ["Z"], ["B"])])
        self.assertTrue(empty.empty)

    def test_score_test_effect_and_fraction_matrix(self):
        scores = self.binary.astype(float) + np.array([0.2, 0.1])
        result = run_score_motif_enrichment(scores, self.groups, [("A vs B", ["A"], ["B"])])
        self.assertGreater(result.set_index("motif_id").loc["M1", "rank_biserial_effect"], 0)
        fractions = motif_fraction_matrix(self.binary, self.groups)
        self.assertEqual(fractions.loc["A", "M1"], 0.75)
        self.assertEqual(fractions.loc["B", "M2"], 1.0)

    def test_plotting_keeps_paired_columns_and_categorical_codes(self):
        paired = pd.DataFrame(
            [[0.9, 0.1, 0.2, 0.8], [0.1, 0.7, 0.8, 0.2]],
            index=["v1", "v2"],
            columns=["M1 REF", "M1 ALT", "M2 REF", "M2 ALT"],
        )
        _, ordered = make_motif_heatmap(paired, title="paired", cluster_rows=True)
        self.assertEqual(list(ordered.columns), list(paired.columns))
        categorical = pd.DataFrame([[-1, 1], [0, 3]], index=["v1", "v2"], columns=["M1", "M2"])
        figure, unchanged = make_variant_categorical_heatmap(categorical, cluster_rows=True)
        self.assertEqual(set(unchanged.to_numpy().ravel()), {-1, 0, 1, 3})
        self.assertEqual(len(figure.data), 1)


if __name__ == "__main__":
    unittest.main()
