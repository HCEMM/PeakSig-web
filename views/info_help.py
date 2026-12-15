"""Privacy, reference, reproducibility, and support information for PeakSig users."""

import streamlit as st

from peaksig.ui_shell import COOKIE_NOTICE
from views.manual import (
    _render_references,
    _render_reproducibility,
    _render_troubleshooting,
)


def render_info_help(tab_container, show_header: bool = True) -> None:
    """Render concise operational information copied from the full manual."""
    with tab_container:
        if show_header:
            st.header("Info & Help")

        st.info(
            "For any issues, mistakes, fixes or potentially new databases, please contact us! "
            "Email: [lorinc.pongor@hcemm.eu](mailto:lorinc.pongor@hcemm.eu)."
        )

        st.subheader("PeakSig privacy & data retention")
        st.markdown(f"{COOKIE_NOTICE} The cookie is named `_streamlit_xsrf`.")
        st.markdown(
            "PeakSig processes uploaded files to run your analyses. If your connection drops, "
            "you may be able to reconnect to the same analysis session within five minutes. "
            "Download any results you want to keep before leaving."
        )
        st.markdown(
            "When enabled, server-side usage statistics count analysis outcomes and group run times by "
            "workflow and week. These statistics do not use cookies or store IP addresses, visitor "
            "identifiers, filenames, or uploaded data."
        )

        with st.expander("Reference collections"):
            _render_references(key_prefix="info_help")

        with st.expander("Reproducibility & limitations"):
            _render_reproducibility()

        with st.expander("Troubleshooting & support"):
            _render_troubleshooting()
