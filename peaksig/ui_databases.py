"""Shared context-first reference database controls for PeakSig workflows."""

from __future__ import annotations

from collections.abc import Mapping

import streamlit as st


CONTEXT_ALL = "All"
DATABASE_CONTEXTS = (
    CONTEXT_ALL,
    "Normal / developmental",
    "Cancer",
    "Mixed / general",
)


def databases_for_context(
    database_config: Mapping[str, Mapping[str, object]], context: str
) -> list[str]:
    """Return matching database names in case-insensitive alphabetical order."""
    names = sorted(database_config.keys(), key=str.casefold)
    if context == CONTEXT_ALL:
        return names
    return [
        name
        for name in names
        if str(database_config[name].get("context", "Mixed / general")) == context
    ]


def assays_for_context(
    database_config: Mapping[str, Mapping[str, object]], context: str
) -> list[str]:
    """Return ordered assay labels available in a navigation context."""
    matching = databases_for_context(database_config, context)
    return list(
        dict.fromkeys(
            str(database_config[name].get("assay", "Other")) for name in matching
        )
    )


def render_database_selector(
    label: str,
    *,
    key: str,
    database_config: Mapping[str, Mapping[str, object]],
    default_database: str | None = None,
    help: str | None = None,
    assay_help: str | None = None,
) -> str:
    """Render context, assay, and database controls and return the database name."""
    context_key = f"{key}_context"
    assay_key = f"{key}_assay"

    if st.session_state.get(context_key) not in DATABASE_CONTEXTS:
        st.session_state[context_key] = CONTEXT_ALL

    selected_context = st.segmented_control(
        "Biological context",
        options=DATABASE_CONTEXTS,
        key=context_key,
        help=(
            "This organizes reference collections for navigation. Mixed/general "
            "collections can contain both cancer and non-cancer tracks."
        ),
    ) or CONTEXT_ALL

    available_assays = assays_for_context(database_config, selected_context)
    assay_options = [CONTEXT_ALL, *available_assays]
    if st.session_state.get(assay_key) not in assay_options:
        st.session_state[assay_key] = CONTEXT_ALL

    assay_col, database_col = st.columns([1, 1.45])
    selected_assay = assay_col.selectbox(
        "Assay / content",
        options=assay_options,
        key=assay_key,
        help=assay_help,
    )

    matching_databases = databases_for_context(database_config, selected_context)
    if selected_assay != CONTEXT_ALL:
        matching_databases = [
            name
            for name in matching_databases
            if str(database_config[name].get("assay", "Other")) == selected_assay
        ]

    if not matching_databases:
        matching_databases = sorted(database_config.keys(), key=str.casefold)

    current_database = st.session_state.get(key)
    if current_database not in matching_databases:
        preferred = default_database if default_database in matching_databases else None
        st.session_state[key] = preferred or matching_databases[0]

    selected_database = database_col.selectbox(
        label,
        options=matching_databases,
        key=key,
        help=help,
    )

    return selected_database
