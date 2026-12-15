import io
import unittest

from streamlit.testing.v1 import AppTest

from views.tab5_genefilter import _read_gene_symbols


APP = """
from unittest.mock import patch
import pandas as pd
import streamlit as st
from views import tab5_genefilter as tab

genes = {
    "ASCL1": {"chrom": "chr1", "start": 2000, "end": 2200, "strand": "+"},
    "TP53": {"chrom": "chr2", "start": 3000, "end": 3500, "strand": "-"},
    "EGFR": {"chrom": "chr3", "start": 1200, "end": 1400, "strand": "+"},
}
st.session_state.setdefault("download_archive", {"tab5": {"table": None, "plot": None}})
st.session_state.setdefault("scored_beds", [])

def score(db_path, bed, pbar=None):
    st.session_state["scored_beds"].append(bed)
    return pd.DataFrame({
        "track_id": [1], "track_name": ["Test"], "giggle_score": [4.5],
        "exact_overlap_query_peaks": [1], "query_peaks_total": [len(bed.splitlines())],
    })

with (
    patch.object(tab, "get_gtf_gene_index", return_value=genes),
    patch.object(tab, "run_peaksig", side_effect=score),
    patch.object(tab, "load_database_mapping", return_value=None),
    patch.object(tab, "merge_track_metadata", side_effect=lambda results, mapping: results),
):
    tab.render_tab5(st.container(), show_header=False)
"""

TARGET = b"chr1\t500\t2500\tASCL1\n"
BACKGROUND = b"chr2\t3000\t5000\tTP53\n"
OTHER = b"chr3\t0\t1700\tEGFR\n"


class GeneBackgroundTests(unittest.TestCase):
    def app(self):
        app = AppTest.from_string(APP).run()
        app.text_area(key="t5_gene_text").set_value("ascl1")
        return app

    def run_enrichment(self, app):
        app.button(key="btn_run_t5_enrich").click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertFalse(
            [item.value for item in app.error if "UI/Python Error" in item.value or "Generation Error" in item.value]
        )
        return app.session_state["scored_beds"]

    def test_blank_background_uses_all_other_genes(self):
        app = self.app()
        self.assertEqual(self.run_enrichment(app), [TARGET, BACKGROUND + OTHER])
        self.assertIn("all other GENCODE genes", app.session_state["t5_gene_set_summary"])

    def test_paste_and_upload_combine_without_reusing_targets(self):
        app = self.app()
        app.text_area(key="t5_background_text").set_value("tp53, ASCL1, NOT_A_GENE")
        app.file_uploader(key="t5_background_file_0").upload(
            "background.csv", b"Description,Symbol\nOne,EGFR\nTwo,TP53\n"
        )
        self.assertEqual(self.run_enrichment(app), [TARGET, BACKGROUND + OTHER])
        self.assertIn("supplied list", app.session_state["t5_gene_set_summary"])
        self.assertIn("Target genes excluded from the custom background: 1.", " ".join(item.value for item in app.warning))
        self.assertIn("Background symbols not found in GENCODE: 1.", " ".join(item.value for item in app.warning))

    def test_pasted_background_uses_the_same_gene_body_settings_as_target(self):
        app = self.app()
        app.text_area(key="t5_background_text").set_value("TP53")
        app.selectbox(key="t5_mode").select("Full Gene Body")
        self.assertEqual(self.run_enrichment(app), [
            b"chr1\t500\t2700\tASCL1\n",
            b"chr2\t2500\t5000\tTP53\n",
        ])

    def test_uploaded_background_changes_scoring_and_can_be_removed(self):
        app = self.app()
        app.file_uploader(key="t5_background_file_0").upload("background.txt", b"TP53\n")
        self.assertEqual(self.run_enrichment(app), [TARGET, BACKGROUND])
        app.file_uploader(key="t5_background_file_0").clear()
        self.assertEqual(self.run_enrichment(app)[-2:], [TARGET, BACKGROUND + OTHER])

    def test_unusable_background_does_not_fall_back(self):
        app = self.app()
        app.text_area(key="t5_background_text").set_value("ASCL1, NOT_A_GENE")
        self.assertEqual(self.run_enrichment(app), [])
        self.assertFalse(app.session_state["t5_beds_ready"])
        self.assertIn("No usable genes remain in the custom background", app.error[0].value)

    def test_example_does_not_inherit_background(self):
        app = self.app()
        app.text_area(key="t5_background_text").set_value("TP53")
        app.file_uploader(key="t5_background_file_0").upload("background.txt", b"TP53\n").run()
        app.button(key="t5_example_btn").click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertEqual(app.text_area(key="t5_background_text").value, "")
        self.assertEqual(app.session_state["scored_beds"], [TARGET, BACKGROUND + OTHER])
        self.assertNotIn("t5_background_file_0", app.session_state["_peaksig_workflow_uploads"])

    def test_parse_plain_text_bom_and_first_gene(self):
        self.assertEqual(
            _read_gene_symbols("Egfr", io.BytesIO(b"\xef\xbb\xbfTP53\nAscl1\n"), "Background"),
            {"ASCL1", "TP53", "EGFR"},
        )
