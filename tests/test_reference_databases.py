import os
import unittest

from config import db_config, db_config_by_id
from peaksig.ui_databases import databases_for_context
from utils import load_database_mapping


class RegistryReferenceDatabaseTests(unittest.TestCase):
    def test_registry_entries_have_required_metadata_and_files(self):
        for name, entry in db_config.items():
            with self.subTest(database=name):
                self.assertIn(
                    entry["context"],
                    {"Normal / developmental", "Cancer", "Mixed / general"},
                )
                self.assertTrue(entry["assay"])
                self.assertTrue(entry["reference_type"])
                for key in ("path", "metadata", "annotation", "tracks"):
                    self.assertTrue(os.path.isfile(entry[key]), (name, key, entry[key]))

    def test_context_filter_uses_registry_labels(self):
        for context in ("Cancer", "Normal / developmental", "Mixed / general"):
            expected = sorted(
                [name for name, entry in db_config.items() if entry["context"] == context],
                key=str.casefold,
            )
            self.assertEqual(databases_for_context(db_config, context), expected)

    def test_nci60_database_is_track_aligned(self):
        entry = db_config_by_id["nci_60_cell_line"]
        mapping = load_database_mapping(entry["map"])
        self.assertEqual(len(mapping), 240)
        self.assertEqual(mapping["track_id"].tolist(), list(range(240)))
        self.assertEqual(
            mapping["Factor"].value_counts().to_dict(),
            {"H3K27ac": 60, "H3K4me3": 60, "H3K9me3": 60, "H4K20me3": 60},
        )
        self.assertTrue({"tissues", "OncoTree1", "OncoTree2", "OncoTree3"}.issubset(mapping.columns))

    def test_sclc_database_uses_registry_defaults_and_annotations(self):
        entry = db_config_by_id["sclc_cell_line"]
        mapping = load_database_mapping(entry["map"])
        self.assertEqual(len(mapping), 14)
        self.assertEqual(mapping["track_id"].tolist(), list(range(14)))
        self.assertEqual(mapping["Factor"].unique().tolist(), ["H3K27ac"])
        self.assertEqual(set(mapping["Subtype"]), {"ASCL1+", "NEUROD1+", "POU2F3+", "YAP1+"})
        self.assertEqual(entry["defaults"]["target_factor"], "H3K27ac")
        self.assertEqual(entry["defaults"]["grouping_annotation"], "Subtype")

    def test_cistrome_databases_use_separate_registry_metadata(self):
        required = {
            "track_name", "Factor", "level_1_system", "level_2_system",
            "level_3_system", "Ontology", "Organ", "broad_organ",
            "organ_slims", "cell_slims", "classification", "cancer",
        }
        for database_id in (
            "cistrome_tranfac",
            "cistrome_chromatin_accessibility",
            "cistrome_histone",
        ):
            with self.subTest(database_id=database_id):
                entry = db_config_by_id[database_id]
                mapping = load_database_mapping(entry["map"])
                self.assertTrue(required.issubset(mapping.columns))


if __name__ == "__main__":
    unittest.main()
