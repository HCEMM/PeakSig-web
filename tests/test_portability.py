import os
import unittest
from pathlib import Path

from config import DB_BASE_DIR
from peaksig.config import EngineConfig
from utils import get_gtf_gene_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PortableBundleTests(unittest.TestCase):
    def test_default_paths_use_sibling_tool_and_generated_runtime(self):
        self.assertEqual(
            Path(DB_BASE_DIR).resolve(),
            (PROJECT_ROOT / "example_runtime/databases").resolve(),
        )
        engine = EngineConfig()
        tool_root = (PROJECT_ROOT.parent / "peaksig_tool").resolve()
        self.assertEqual(engine.binary, tool_root / "target/release/peaksig")
        self.assertEqual(
            engine.matrix_binary,
            tool_root / "target/release/peaksig_matrix",
        )

    def test_compact_gene_index_supports_gene_lookup(self):
        gene_index = get_gtf_gene_index()
        self.assertIn("ASCL1", gene_index)
        self.assertEqual(gene_index["ASCL1"]["chrom"], "chr12")
        self.assertGreater(len(gene_index), 70_000)

    def test_launchers_are_executable(self):
        for filename in ("setup_example_site.sh", "run_example_site.sh"):
            path = PROJECT_ROOT / filename
            self.assertTrue(path.is_file())
            self.assertTrue(os.access(path, os.X_OK))


if __name__ == "__main__":
    unittest.main()
