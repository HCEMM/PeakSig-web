import json
import tempfile
import unittest
from pathlib import Path

from peaksig.reproducibility import build_manifest, manifest_json, sha256_bytes


class ReproducibilityTests(unittest.TestCase):
    def test_manifest_records_inputs_database_and_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "db.bedxp2"
            database.write_bytes(b"db")
            manifest = build_manifest(
                analysis_type="enrichment", input_name="query.bed", input_bytes=b"chr1\t0\t1\n",
                database_path=database, parameters={"score": "giggle"}, engine_path=Path("/bin/sh")
            )
        decoded = json.loads(manifest_json(manifest))
        self.assertEqual(decoded["input"]["sha256"], sha256_bytes(b"chr1\t0\t1\n"))
        self.assertEqual(decoded["parameters"]["score"], "giggle")
        self.assertEqual(decoded["reference_database"]["assembly"], "hg38")


if __name__ == "__main__":
    unittest.main()
