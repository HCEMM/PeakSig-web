"""Reference, reproducibility, and support information for PeakSig users."""

import streamlit as st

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

        with st.expander("Reference collections"):
            _render_references(key_prefix="info_help")

        with st.expander("Reproducibility & limitations"):
            _render_reproducibility()

        with st.expander("Troubleshooting & support"):
            _render_troubleshooting()
