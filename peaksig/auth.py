"""Lightweight session authentication for local and internal PeakSig deployments."""

from __future__ import annotations

import hmac
import os
from pathlib import Path

import streamlit as st


AUTHENTICATED_KEY = "_peaksig_authenticated"
AUTHENTICATED_USER_KEY = "_peaksig_authenticated_user"
DEFAULT_USERNAME = "PongorLAB"
DEFAULT_PASSWORD = "peaksig123"
APP_ROOT = Path(__file__).resolve().parents[1]
LOGIN_LOGO = APP_ROOT / "assets" / "branding" / "peaksig-logo-full.svg"


def _configured_credentials() -> tuple[str, str]:
    """Return secrets/env credentials, falling back to the requested local login."""
    username = os.environ.get("PEAKSIG_USERNAME", DEFAULT_USERNAME)
    password = os.environ.get("PEAKSIG_PASSWORD", DEFAULT_PASSWORD)
    try:
        auth_secrets = st.secrets.get("auth", {})
        username = str(auth_secrets.get("username", username))
        password = str(auth_secrets.get("password", password))
    except Exception:
        # Streamlit raises when no secrets file exists; local defaults remain valid.
        pass
    return username, password


def render_login_gate() -> bool:
    """Render the login form and return whether the current session is authenticated."""
    if st.session_state.get(AUTHENTICATED_KEY, False):
        return True

    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="stMainBlockContainer"] {
            max-width: 34rem;
            padding-top: 10vh;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if LOGIN_LOGO.exists():
        st.image(str(LOGIN_LOGO), width=280)
    st.subheader("Sign in to PeakSig")
    st.caption("Enter the laboratory credentials to open the analysis workspace.")

    with st.form("peaksig_login_form", clear_on_submit=False):
        username = st.text_input("Username", key="_peaksig_login_username")
        password = st.text_input(
            "Password",
            type="password",
            key="_peaksig_login_password",
        )
        submitted = st.form_submit_button(
            "Log in",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        expected_username, expected_password = _configured_credentials()
        username_matches = hmac.compare_digest(str(username), expected_username)
        password_matches = hmac.compare_digest(str(password), expected_password)
        if username_matches and password_matches:
            st.session_state[AUTHENTICATED_KEY] = True
            st.session_state[AUTHENTICATED_USER_KEY] = expected_username
            st.session_state.pop("_peaksig_login_password", None)
            st.rerun()
        else:
            st.error("Incorrect username or password.")
    return False


def render_logout_control() -> None:
    """Provide a compact logout action in the authenticated sidebar."""
    with st.sidebar:
        st.divider()
        if st.button("Log out", key="_peaksig_logout", use_container_width=True):
            st.session_state[AUTHENTICATED_KEY] = False
            st.session_state.pop(AUTHENTICATED_USER_KEY, None)
            st.rerun()
