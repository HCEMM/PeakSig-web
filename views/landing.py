"""Visual workflow chooser shown when PeakSig opens."""

from pathlib import Path

import streamlit as st

APP_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_GUIDE = APP_ROOT / "assets" / "landing" / "peaksig-workflow-guide.svg"


def render_landing(tab_container, show_header: bool = True) -> None:
    """Render the input-to-workflow decision guide."""
    with tab_container:
        if show_header:
            st.title("Choose your PeakSig workflow")
            st.write("Match your input and question to the most suitable analysis.")

        access_notice, genome_notice = st.columns(2)
        access_notice.success(
            "This webserver is free and open to all users and does not require a login."
        )
        genome_notice.warning(
            "All PeakSig reference databases are indexed on human hg38."
        )
        guide_column, _ = st.columns([3, 1])
        guide_column.image(str(WORKFLOW_GUIDE), width="stretch")
        st.warning(
            "Tutorials, input, figures tutorials and manuals can be found on the "
            "Manual & tutorials page."
        )
        st.markdown(
            "**License:** PeakSig website content is licensed under "
            "[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)"
        )
