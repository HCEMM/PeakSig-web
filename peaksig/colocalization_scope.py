"""Shared factor-track annotation controls for co-localization workflows."""

from __future__ import annotations

import re
from collections.abc import Mapping

import pandas as pd
import streamlit as st

from peaksig.ui_grouping import available_grouping_columns, find_column


MATCH_ENRICHMENT_FILTER = "Match enrichment grouping filter"
ALL_ANNOTATION_CATEGORIES = "Use all annotation categories"
GROUP_ONE_FACTOR = "Group one factor by annotation"
INDIVIDUAL_TRACKS = "Individual tracks (grouped columns)"
ANNOTATION_OVERLAP = "Annotation overlap (%)"

_TRACK_SUFFIX = re.compile(
    r"(\.bed|\.narrowpeak|\.broadpeak|\.gz|\.se|\.pe).*$",
    flags=re.IGNORECASE,
)
_GEO_SAMPLE_ACCESSION = re.compile(r"(?:^|[^A-Z0-9])(GSM\d+)(?:[^A-Z0-9]|$)", re.IGNORECASE)
_INVALID = {"", "none", "unknown", "nan", "na", "null", "-", "unannotated"}


def clean_track_name(value: object) -> str:
    """Return the database-compatible stem of a reference track name."""
    stem = _TRACK_SUFFIX.sub("", str(value).strip())
    accession = _GEO_SAMPLE_ACCESSION.search(stem)
    # Cistrome BEDXP2 columns retain processing suffixes such as
    # ``GSM2842766_sort_peaks``, while the curated metadata uses ``GSM2842766``.
    return accession.group(1).upper() if accession else stem


def normalize_enrichment_filter(
    selection: Mapping[str, object] | None,
) -> dict[str, object]:
    """Normalize either grouping-control return shape into one filter mapping."""
    if not selection:
        return {"column": None, "values": []}
    column = selection.get("column") or selection.get("filter_group_column")
    values = selection.get("values") or selection.get("selected_filter_values") or []
    return {
        "column": str(column) if column else None,
        "values": [str(value) for value in values if str(value).strip()],
    }


def _usable_values(series: pd.Series) -> list[str]:
    values = series.astype("string").str.strip()
    values = values[~values.str.lower().isin(_INVALID)]
    return sorted(values.dropna().astype(str).unique().tolist())


def render_factor_annotation_scope(
    frame: pd.DataFrame,
    *,
    key_prefix: str,
    enrichment_filter: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Render the shared factor-track annotation scope and grouped-display controls."""
    normalized_filter = normalize_enrichment_filter(enrichment_filter)
    annotation_columns = available_grouping_columns(frame)

    mode = st.selectbox(
        "Factor group annotation scope",
        options=[
            MATCH_ENRICHMENT_FILTER,
            ALL_ANNOTATION_CATEGORIES,
            GROUP_ONE_FACTOR,
        ],
        key=f"{key_prefix}_annotation_scope",
        help=(
            "Reuse the enrichment plot's annotation filter, include every annotated track, "
            "or inspect one factor across categories of a selected annotation."
        ),
    )

    if mode == MATCH_ENRICHMENT_FILTER:
        column = normalized_filter["column"]
        values = list(normalized_filter["values"])
        if column and values:
            st.caption(f"Using the enrichment filter: {column} = {', '.join(values)}")
        elif column:
            st.caption(f"Using all categories from the enrichment filter annotation: {column}.")
        else:
            st.caption("No enrichment category filter is active, so all factor tracks are used.")
        return {
            "mode": mode,
            "annotation_column": column,
            "categories": values,
            "grouped": False,
            "display": None,
        }

    if mode == ALL_ANNOTATION_CATEGORIES:
        st.caption("All available tracks for the selected factor(s) are used.")
        return {
            "mode": mode,
            "annotation_column": None,
            "categories": [],
            "grouped": False,
            "display": None,
        }

    if not annotation_columns:
        st.warning("No categorical track annotations are available for grouped factor display.")
        return {
            "mode": mode,
            "annotation_column": None,
            "categories": [],
            "grouped": True,
            "display": ANNOTATION_OVERLAP,
        }

    default_annotation = normalized_filter.get("column")
    if default_annotation not in annotation_columns:
        default_annotation = next(
            (
                column
                for preferred in ("broad_organ", "Organ", "classification", "cancer")
                for column in annotation_columns
                if column.lower() == preferred.lower()
            ),
            annotation_columns[0],
        )
    annotation_col, category_col, display_col = st.columns([1.1, 1.8, 1.2])
    annotation_key = f"{key_prefix}_group_annotation"
    if st.session_state.get(annotation_key) not in annotation_columns:
        st.session_state.pop(annotation_key, None)
    selected_annotation = annotation_col.selectbox(
        "Filter Grouping Annotation",
        options=annotation_columns,
        index=annotation_columns.index(default_annotation),
        key=annotation_key,
        help="Choose the track annotation used to group columns in the single-factor heatmap.",
    )
    actual_column = find_column(frame, selected_annotation) or selected_annotation
    category_options = _usable_values(frame[actual_column]) if actual_column in frame.columns else []
    selected_categories = category_col.multiselect(
        "Filter categories to keep",
        options=category_options,
        default=[],
        placeholder="All categories (type to search)",
        key=f"{key_prefix}_group_categories::{selected_annotation}",
        help="Select categories to retain, or leave empty to show every category.",
    )
    display_key = f"{key_prefix}_group_display"
    if st.session_state.get(display_key) != ANNOTATION_OVERLAP:
        st.session_state.pop(display_key, None)
    display = display_col.selectbox(
        "Annotation heatmap display",
        options=[ANNOTATION_OVERLAP],
        key=display_key,
        disabled=True,
        help=(
            "Reference tracks are aggregated within each annotation category as percentage "
            "overlap per locus. Individual-track heatmaps are temporarily unavailable to "
            "avoid oversized browser messages."
        ),
    )
    return {
        "mode": mode,
        "annotation_column": selected_annotation,
        "categories": list(selected_categories),
        "grouped": True,
        "display": display,
    }


def apply_factor_annotation_scope(
    frame: pd.DataFrame,
    scope: Mapping[str, object],
) -> pd.DataFrame:
    """Filter track-level results according to the selected annotation scope."""
    result = frame.copy()
    column = scope.get("annotation_column")
    categories = [str(value) for value in scope.get("categories", [])]
    if not column or not categories:
        return result
    actual_column = find_column(result, str(column))
    if actual_column is None:
        return result.iloc[0:0].copy()
    return result[
        result[actual_column].astype("string").str.strip().isin(categories)
    ].copy()


def prepare_grouped_factor_matrix(
    track_matrix: pd.DataFrame,
    track_metadata: pd.DataFrame,
    *,
    annotation_column: str,
    display: str,
) -> tuple[pd.DataFrame, list[str], bool]:
    """Order individual tracks by annotation or aggregate them to category percentages."""
    if track_matrix.empty or track_metadata.empty:
        return pd.DataFrame(index=track_matrix.index), [], display == ANNOTATION_OVERLAP
    track_column = find_column(track_metadata, "track_name")
    annotation = find_column(track_metadata, annotation_column)
    if track_column is None or annotation is None:
        return pd.DataFrame(index=track_matrix.index), [], display == ANNOTATION_OVERLAP

    metadata = track_metadata[[track_column, annotation]].dropna().copy()
    metadata["_clean_track"] = metadata[track_column].map(clean_track_name)
    metadata["_category"] = metadata[annotation].astype("string").str.strip()
    metadata = metadata[~metadata["_category"].str.lower().isin(_INVALID)]
    exact_to_category = metadata.drop_duplicates(track_column).set_index(track_column)["_category"].to_dict()
    clean_to_category = metadata.drop_duplicates("_clean_track").set_index("_clean_track")["_category"].to_dict()

    selected_columns: list[str] = []
    column_categories: list[str] = []
    for column in track_matrix.columns:
        category = exact_to_category.get(str(column), clean_to_category.get(clean_track_name(column)))
        if category is None or pd.isna(category):
            continue
        selected_columns.append(column)
        column_categories.append(str(category))
    if not selected_columns:
        return pd.DataFrame(index=track_matrix.index), [], display == ANNOTATION_OVERLAP

    ordered_pairs = sorted(
        zip(selected_columns, column_categories),
        key=lambda item: (item[1].casefold(), clean_track_name(item[0]).casefold()),
    )
    selected_columns = [column for column, _ in ordered_pairs]
    column_categories = [category for _, category in ordered_pairs]
    scoped = (track_matrix.loc[:, selected_columns] > 0).astype(float)

    if display == ANNOTATION_OVERLAP:
        aggregated = pd.DataFrame(index=scoped.index)
        for category in dict.fromkeys(column_categories):
            columns = [
                column
                for column, column_category in zip(selected_columns, column_categories)
                if column_category == category
            ]
            aggregated[category] = scoped[columns].mean(axis=1).mul(100.0)
        aggregated.attrs["column_groups"] = list(aggregated.columns)
        aggregated.attrs["preaggregated_percent"] = True
        return aggregated, list(aggregated.columns), True

    display_names: list[str] = []
    seen: dict[str, int] = {}
    for column, category in zip(selected_columns, column_categories):
        base = f"{category} | {clean_track_name(column)}"
        seen[base] = seen.get(base, 0) + 1
        display_names.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    scoped.columns = display_names
    scoped = scoped.mul(100.0)
    scoped.attrs["column_groups"] = column_categories
    scoped.attrs["preaggregated_percent"] = False
    return scoped, display_names, False


def aggregate_matrix_by_annotation(
    matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Collapse grouped track columns to mean track-overlap percentages by category."""
    if matrix.empty:
        return matrix.copy()
    groups = list(matrix.attrs.get("column_groups", []))
    if len(groups) != matrix.shape[1]:
        return matrix.copy()
    if bool(matrix.attrs.get("preaggregated_percent", False)):
        return matrix.copy()

    values = matrix.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if values.to_numpy(dtype=float).size and values.to_numpy(dtype=float).max() <= 1.0:
        values = values.mul(100.0)
    aggregated = pd.DataFrame(index=matrix.index)
    for category in dict.fromkeys(str(group) for group in groups):
        columns = [
            column
            for column, group in zip(matrix.columns, groups)
            if str(group) == category
        ]
        aggregated[category] = values[columns].mean(axis=1)
    aggregated.attrs["column_groups"] = list(aggregated.columns)
    aggregated.attrs["preaggregated_percent"] = True
    return aggregated


def scope_signature(scope: Mapping[str, object]) -> tuple[object, ...]:
    """Return a stable, hashable signature for cached co-localization results."""
    return (
        scope.get("mode"),
        scope.get("annotation_column"),
        tuple(scope.get("categories", [])),
        bool(scope.get("grouped")),
        scope.get("display"),
    )
