import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from peaksig.exceptions import InputValidationError
from peaksig.usage_metrics import UsageRun, percentile_range, read_weekly_usage, record_run

ROOT = Path(__file__).resolve().parents[1]


class UsageMetricsTests(unittest.TestCase):
    def setUp(self):
        private_dir = tempfile.TemporaryDirectory()
        self.addCleanup(private_dir.cleanup)
        self.path = Path(private_dir.name) / "weekly.sqlite3"
        environment = patch.dict(os.environ, {"PEAKSIG_USAGE_DB": str(self.path)})
        environment.start()
        self.addCleanup(environment.stop)

    def test_collection_is_off_by_default(self):
        with patch.dict(os.environ, {"PEAKSIG_USAGE_DB": ""}):
            with UsageRun("region_enrichment"):
                pass
            self.assertEqual(read_weekly_usage(), [])
        self.assertFalse(self.path.exists())

    def test_aggregate_schema_permissions_and_pruning(self):
        self.assertEqual(read_weekly_usage(), [])
        self.assertFalse(self.path.exists())
        record_run("pseudobulk", succeeded=True, elapsed=4.123456)
        record_run("pseudobulk", succeeded=True, elapsed=3.0)
        record_run("user-supplied.bed", succeeded=True, elapsed=3.0)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with closing(sqlite3.connect(self.path)) as db, db:
            columns = [column[1] for column in db.execute("PRAGMA table_info(weekly_usage)")]
            self.assertEqual(columns, ["week_start", "workflow", "succeeded", "runtime_bucket", "runs"])
            db.execute("INSERT INTO weekly_usage VALUES ('2000-01-03', 'gwas', 0, -1, 2)")
        record_run("pseudobulk", succeeded=True, elapsed=3.5)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM weekly_usage").fetchone()[0], 1)
        [(week, workflow, completed, bucket, count)] = read_weekly_usage()
        self.assertRegex(week, r"^\d{4}-\d{2}-\d{2}$")
        self.assertEqual((workflow, completed, count), ("pseudobulk", 1, 3))
        self.assertEqual(percentile_range({bucket: 3}, 0.95), "2–<5 s")
        self.assertEqual(percentile_range({}, 0.5), "—")

    def test_concurrent_attempts_and_failure_handling(self):
        def finish(_):
            run = UsageRun("gwas")
            run.finish(succeeded=True)
            run.finish(succeeded=True)  # A single run cannot be recorded twice.

        with ThreadPoolExecutor(max_workers=8) as workers:
            list(workers.map(finish, range(40)))
        with self.assertRaises(RuntimeError), UsageRun("gwas"):
            raise RuntimeError("sensitive exception text")
        with self.assertRaises(InputValidationError), UsageRun("gwas"):
            raise InputValidationError("sensitive input")
        with self.assertRaises(KeyboardInterrupt), UsageRun("gwas"):
            raise KeyboardInterrupt
        with UsageRun("gwas") as run:
            run.skip()
        rows = read_weekly_usage()
        self.assertEqual(sum(row[-1] for row in rows if row[2]), 40)
        self.assertEqual(sum(row[-1] for row in rows if not row[2]), 1)
        self.assertNotIn(b"sensitive", self.path.read_bytes())

    def test_store_error_cannot_break_an_analysis(self):
        with patch.dict(os.environ, {"PEAKSIG_USAGE_DB": str(self.path / "missing.sqlite3")}):
            with self.assertLogs("peaksig.usage_metrics", level="WARNING") as logs:
                with UsageRun("gwas"):
                    pass
        self.assertNotIn(str(self.path), logs.output[0])

    def test_dashboard_requires_loopback_and_renders_synthetic_totals(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        record_run("pseudobulk", succeeded=True, elapsed=6)
        record_run("pseudobulk", succeeded=False, elapsed=1)
        get_option = st.get_option
        for bind in ("0.0.0.0", "127.0.0.1"):
            def configured_option(name, address=bind):
                return address if name == "server.address" else get_option(name)

            with patch.object(st, "get_option", side_effect=configured_option):
                app = AppTest.from_file(ROOT / "usage_dashboard.py", default_timeout=30).run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            if bind == "0.0.0.0":
                self.assertIn("loopback", app.error[0].value)
                self.assertFalse(app.dataframe)
            else:
                frame = app.dataframe[0].value.set_index("Workflow")
                row = frame.loc["[Pseudo]bulk Profiling"]
                self.assertEqual(row["Runs"], 2)
                self.assertEqual(row["Failure rate (%)"], 50)
                self.assertEqual(row["Median runtime"], "5–<10 s")
