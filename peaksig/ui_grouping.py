"""Reusable Streamlit controls for metadata-aware factor enrichment views."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import hashlib
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import database_defaults, database_id
from scipy.stats import mannwhitneyu

from peaksig.heatmap_rendering import heatmap_cell_count, render_adaptive_heatmap
from peaksig.plot_styling import apply_black_plot_text
from peaksig.ui_shell import (
    create_refinement_panels,
    get_active_color_scheme,
    render_boxplot_controls,
    render_minimum_boxplot_samples,
)


GROUPING_CANDIDATES = (
    "level_1_system",
    "level_2_system",
    "level_3_system",
    "broad_organ",
    "broad_tissue",
    "Organ",
    "tissues",
    "organ_slims",
    "cell_slims",
    "OncoTree1",
    "OncoTree2",
    "OncoTree3",
    "cancer_type",
    "Subtype",
    "Ontology",
    "tissue",
    "Tissue",
    "biotype",
    "Cell_Type",
    "cell_type",
    "Cell_line",
    "cell_line",
)

SINGLE_OBSERVATION_REFERENCE_IDS = frozenset({"catlas_human_enhancer", "fetal_lung"})
SINGLE_OBSERVATION_REFERENCES = frozenset({"catlas human enhancer", "fetal lung"})


def is_single_observation_reference(database_name: str | None) -> bool:
    """Return whether each biological label represents one reference track."""
    if database_id(database_name) in SINGLE_OBSERVATION_REFERENCE_IDS:
        return True
    normalized = " ".join(str(database_name or "").strip().lower().split())
    return normalized in SINGLE_OBSERVATION_REFERENCES


def _usable_values(series: pd.Series) -> list[str]:
    cleaned = series.astype("string").str.strip()
    invalid = cleaned.str.lower().isin({"", "none", "unknown", "nan", "na", "null", "-"})
    return sorted(cleaned[~invalid & cleaned.notna()].unique().tolist())


def find_column(frame: pd.DataFrame, name: str) -> str | None:
    return {column.lower(): column for column in frame.columns}.get(name.lower())


def available_grouping_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for candidate in GROUPING_CANDIDATES:
        actual = find_column(frame, candidate)
        if actual and actual not in columns and _usable_values(frame[actual]):
            columns.append(actual)
    return columns


def count_grouping_values(
    frames: list[pd.DataFrame],
    group_column: str,
    *,
    factor_value: str | None = None,
) -> int:
    """Count usable grouping values across result frames after an optional factor filter."""
    values: set[str] = set()
    for frame in frames:
        actual_group = find_column(frame, group_column)
        if actual_group is None:
            continue
        scoped = frame
        factor_col = find_column(scoped, "Factor")
        if factor_value and factor_value != "ALL Factors" and factor_col:
            scoped = scoped[
                scoped[factor_col].astype("string").str.strip() == factor_value
            ]
        if not scoped.empty:
            values.update(_usable_values(scoped[actual_group]))
    return len(values)


def filter_boxplot_rows(
    frame: pd.DataFrame,
    group_column: str,
    minimum_samples: int,
) -> pd.DataFrame:
    """Keep plot rows meeting a total-sample threshold before any visual split."""
    if frame.empty or group_column not in frame.columns or minimum_samples <= 1:
        return frame.copy()
    group_sizes = frame.groupby(group_column, observed=True, dropna=False).size()
    retained_groups = group_sizes[group_sizes >= minimum_samples].index
    return frame[frame[group_column].isin(retained_groups)].copy()


def categorical_plot_height(
    category_count: int,
    *,
    split: bool = False,
    has_legend: bool = False,
    minimum: int = 300,
    maximum: int = 1000,
) -> int:
    """Return a compact, row-aware height for horizontal categorical plots."""
    row_height = 58 if split else 46
    overhead = 180 if has_legend else 135
    return min(maximum, max(minimum, overhead + max(1, int(category_count)) * row_height))


def render_grouping_annotation_filter(
    frames: pd.DataFrame | Sequence[pd.DataFrame],
    *,
    key_prefix: str,
    factor_value: str | None = None,
) -> dict[str, object] | None:
    """Render an independent metadata-column and category display filter."""
    frame_list = [frames] if isinstance(frames, pd.DataFrame) else list(frames)
    annotation_columns: list[str] = []
    for frame in frame_list:
        for column in available_grouping_columns(frame):
            if column not in annotation_columns:
                annotation_columns.append(column)
    if not annotation_columns:
        return None

    annotation_column, values_column = st.columns([1.0, 2.0])
    selected_annotation = annotation_column.selectbox(
        "Filter Grouping Annotation",
        options=["None"] + annotation_columns,
        index=0,
        key=f"{key_prefix}_annotation::{factor_value or 'all'}",
        help=(
            "Choose an additional metadata field used only to subset the displayed plot. "
            "This is independent of the Grouping Annotation used to draw plot rows."
        ),
    )
    if selected_annotation == "None":
        values_column.caption("Choose a filter annotation to select categories to keep.")
        return None

    values: set[str] = set()
    for frame in frame_list:
        actual_annotation = find_column(frame, selected_annotation)
        if actual_annotation is None:
            continue
        scoped = frame
        factor_column = find_column(scoped, "Factor")
        if factor_value and factor_value not in {"ALL Factors", "ATAC"} and factor_column:
            scoped = scoped[
                scoped[factor_column].astype("string").str.strip().eq(str(factor_value))
            ]
        values.update(_usable_values(scoped[actual_annotation]))

    options = sorted(values)
    if not options:
        return None
    selected_values = values_column.multiselect(
        "Filter categories to keep",
        options=options,
        default=[],
        placeholder="All categories (type to search)",
        key=f"{key_prefix}_values::{selected_annotation}::{factor_value or 'all'}",
        help=(
            "Select one or more categories to retain. Leave empty to keep all categories. "
            "Only the displayed plot is filtered."
        ),
    )
    return {"column": selected_annotation, "values": list(selected_values)}


def render_responsive_plotly_chart(
    figure,
    *,
    key: str,
    min_container_height: int = 500,
    max_container_height: int = 900,
    viewport_fraction: float = 1.0,
) -> None:
    """Render a Plotly figure in a readable, optionally scrollable viewport.

    The fractional height is intended to constrain long categorical plots. It
    must not collapse a one- or few-row enrichment plot below its normal
    compact figure height.
    """
    apply_black_plot_text(figure)
    if heatmap_cell_count(figure) > 1_000_000:
        render_adaptive_heatmap(figure, key=key)
        return
    figure_height = int(figure.layout.height or 450)
    fraction = min(1.0, max(0.1, float(viewport_fraction)))
    viewport_height = min(
        int(max_container_height),
        max(int(min_container_height), int(round(figure_height * fraction))),
    )
    if figure_height > viewport_height:
        # Streamlit's built-in fixed-height container can create a second
        # overflow layer around a Plotly chart. Use one keyed CSS viewport so
        # only the outer plot container owns vertical scrolling.
        viewport_key = f"plot_viewport_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"
        st.markdown(
            f"""
            <style>
            .st-key-{viewport_key} {{
                max-height: {viewport_height}px;
                overflow-y: auto !important;
                overflow-x: hidden !important;
                scrollbar-gutter: stable;
            }}
            .st-key-{viewport_key} [data-testid="stPlotlyChart"] {{
                overflow: visible !important;
            }}
            .st-key-{viewport_key} > [data-testid="stElementContainer"] {{
                overflow: visible !important;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key=viewport_key):
            st.plotly_chart(figure, width="stretch", key=key)
    else:
        st.plotly_chart(figure, width="stretch", key=key)


def render_factor_grouping_controls(
    frame: pd.DataFrame,
    *,
    key_prefix: str,
    default_label: str = "track_name",
    prefer_broad_organ: bool = False,
    database_name: str | None = None,
    return_selection: bool = False,
    primary_columns=None,
    annotation_filter_panel=None,
):
    """Render consistent factor, annotation, and organ/tissue-value filters.

    Returns a filtered copy and the selected categorical column for plotting.
    If factor metadata is unavailable, the input is returned with its existing
    best label so legacy/custom databases retain their previous behavior.
    """
    result = frame.copy()
    factor_col = find_column(result, "Factor")
    if factor_col is None or not _usable_values(result[factor_col]):
        selection = {
            "factor_column": None,
            "selected_factor": None,
            "group_column": default_label,
            "filter_group_column": None,
            "selected_filter_values": [],
        }
        if return_selection:
            return result, default_label, selection
        return result, default_label

    grouping_columns = available_grouping_columns(result)
    first, second = primary_columns if primary_columns is not None else st.columns(2)
    factor_values = _usable_values(result[factor_col])
    factor_options = ["ALL Factors"] + factor_values
    subtype_col = find_column(result, "Subtype")
    active_database_id = database_id(database_name) or "default"
    active_defaults = database_defaults(database_name)
    configured_factor = active_defaults.get("target_factor")
    configured_group = active_defaults.get("grouping_annotation")
    use_cistrome_accessibility_defaults = (
        active_database_id == "cistrome_chromatin_accessibility"
        and "ATAC" in factor_options
    )
    use_sclc_defaults = (
        factor_values == ["H3K27ac"]
        and subtype_col is not None
        and bool(_usable_values(result[subtype_col]))
    )
    state_suffix = active_database_id
    if configured_factor in factor_options:
        default_factor_index = factor_options.index(configured_factor)
    elif use_cistrome_accessibility_defaults:
        default_factor_index = factor_options.index("ATAC")
    elif use_sclc_defaults:
        default_factor_index = factor_options.index("H3K27ac")
    else:
        default_factor_index = 0
    selected_factor = first.selectbox(
        "Target Factor",
        factor_options,
        index=default_factor_index,
        key=f"{key_prefix}_factor::{state_suffix}",
        help="Restrict the plot to one assay or factor, or retain all available factors.",
    )
    grouping_options = [factor_col] + grouping_columns
    broad_organ_col = find_column(result, "broad_organ")
    organ_col = find_column(result, "Organ")
    use_broad_organ_default = (
        prefer_broad_organ
        and selected_factor != "ALL Factors"
        and broad_organ_col in grouping_options
    )
    if configured_group in grouping_options:
        default_group_index = grouping_options.index(configured_group)
    elif use_cistrome_accessibility_defaults and organ_col in grouping_options:
        default_group_index = grouping_options.index(organ_col)
    elif use_sclc_defaults:
        default_group_index = grouping_options.index(subtype_col)
    elif use_broad_organ_default:
        default_group_index = grouping_options.index(broad_organ_col)
    else:
        default_group_index = 0
    selected_group = second.selectbox(
        "Grouping Annotation",
        grouping_options,
        index=default_group_index,
        key=f"{key_prefix}_group::{state_suffix}::{selected_factor}",
        help="Choose how enrichment tracks are aggregated and displayed.",
    )

    if selected_factor != "ALL Factors":
        result = result[result[factor_col].astype("string").str.strip() == selected_factor].copy()

    with annotation_filter_panel if annotation_filter_panel is not None else nullcontext():
        filter_selection = render_grouping_annotation_filter(
            result,
            key_prefix=f"{key_prefix}_group_filter::{state_suffix}",
            factor_value=selected_factor,
        )

    if filter_selection and filter_selection["values"]:
        filter_column = find_column(result, str(filter_selection["column"]))
        if filter_column:
            result = result[
                result[filter_column].astype("string").str.strip().isin(filter_selection["values"])
            ].copy()

    for column in {factor_col, selected_group}:
        result[column] = (
            result[column]
            .replace(r"(?i)^\s*(none|unknown|nan|na|null|-|)\s*$", np.nan, regex=True)
            .fillna("Unannotated")
        )
    selection = {
        "factor_column": factor_col,
        "selected_factor": selected_factor,
        "group_column": selected_group,
        "filter_group_column": filter_selection["column"] if filter_selection else None,
        "selected_filter_values": list(filter_selection["values"]) if filter_selection else [],
    }
    if return_selection:
        return result, selected_group, selection
    return result, selected_group


def render_cluster_enrichment_refinement(
    frame: pd.DataFrame,
    *,
    grouping_key: str,
    boxplot_key: str,
    metric_key: str,
    top_groups_key: str,
    default_label: str,
    database_name: str,
):
    """Draw one row of primary controls above the optional refinement panels."""
    factor_col = find_column(frame, "Factor")
    has_factor = factor_col is not None and bool(_usable_values(frame[factor_col]))
    columns = st.columns([1.5, 1.5, 1.2, 1.1] if has_factor else 2, gap="small")
    top_groups = columns[-2].number_input(
        "Top Factors/Groups", min_value=1, max_value=500, value=25, step=1,
        key=top_groups_key,
        help="Limit the number of ranked categories shown. Each boxplot retains all tracks in its category.",
    )
    min_samples = render_minimum_boxplot_samples(
        key_prefix=boxplot_key, container=columns[-1], database_name=database_name,
    )
    annotation_panel, plot_col = create_refinement_panels(
        key_prefix=boxplot_key,
        show_annotation_filters=has_factor and bool(available_grouping_columns(frame)),
    )
    filtered, label, selection = render_factor_grouping_controls(
        frame, key_prefix=grouping_key, default_label=default_label,
        database_name=database_name, prefer_broad_organ="ENCODE" in str(database_name).upper(),
        return_selection=True, primary_columns=columns[:2] if has_factor else None,
        annotation_filter_panel=annotation_panel,
    )
    with plot_col:
        metric, metric_column = render_boxplot_controls(
            key_prefix=boxplot_key, metric_key=metric_key, expander_key=f"{boxplot_key}_plot_settings",
        )
    return filtered, label, selection, top_groups, min_samples, metric, metric_column


def add_bordered_boxplot_points(
    figure,
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    category_order: list | None = None,
    force_bar: bool = False,
    settings_key_prefix: str = "enrichment_box",
):
    """Apply shared enrichment distribution styling.

    Single-observation categories are rendered as bars because a box and its
    sample point carry no distributional information. ``force_bar`` is used
    for CATlas and Fetal Lung so their one-track-per-cell-type design remains
    consistent across every enrichment workflow.
    """
    if frame.empty or x not in frame.columns or y not in frame.columns:
        return figure

    show_points = st.session_state.get(f"{settings_key_prefix}_show_points", True)
    color_mode = st.session_state.get(f"{settings_key_prefix}_point_colors", "Metadata colors")
    box_layer = st.session_state.get(f"{settings_key_prefix}_layer", "Background")
    outlier_mode = st.session_state.get(f"{settings_key_prefix}_outliers", "Include outliers")
    axis_scale = st.session_state.get(f"{settings_key_prefix}_axis_scale", "Linear")
    split_choice = st.session_state.get(f"{settings_key_prefix}_split", "None")
    min_row_n = int(st.session_state.get(f"{settings_key_prefix}_min_row_n", 1))
    min_group_n = int(st.session_state.get(f"{settings_key_prefix}_min_group_n", 5))

    points = frame.copy()
    points[x] = pd.to_numeric(points[x], errors="coerce")
    points = points.dropna(subset=[x, y])

    original_height = figure.layout.height
    original_x_title = figure.layout.xaxis.title.text or x
    original_y_title = figure.layout.yaxis.title.text or y
    initial_group_sizes = points.groupby(y, observed=True, dropna=False).size()
    use_bar_chart = force_bar or (
        not initial_group_sizes.empty and int(initial_group_sizes.max()) <= 1
    )

    # The row threshold intentionally uses the unsplit y category. For example,
    # 3 cancer + 3 non-cancer tracks retain a six-sample row at a threshold of 5.
    if not force_bar:
        points = filter_boxplot_rows(points, y, min_row_n)
        if category_order:
            retained = set(points[y].drop_duplicates().tolist())
            category_order = [category for category in category_order if category in retained]

    if points.empty:
        empty_figure = go.Figure()
        empty_figure.update_layout(
            template="simple_white",
            height=original_height,
            xaxis_title=original_x_title,
            yaxis_title=original_y_title,
            annotations=[dict(
                text=f"No boxplot rows have at least {min_row_n} samples.",
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
            )],
        )
        return empty_figure

    if outlier_mode.startswith("Hide"):
        grouped_values = points.groupby(y, observed=True, dropna=False)[x]
        q1 = grouped_values.transform(lambda values: values.quantile(0.25))
        q3 = grouped_values.transform(lambda values: values.quantile(0.75))
        iqr = q3 - q1
        keep = iqr.eq(0) | points[x].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        points = points[keep].copy()

    use_log_axis = axis_scale.startswith("Log")
    is_giggle_metric = "giggle" in x.lower()
    if use_log_axis and is_giggle_metric:
        points[x] = points[x].clip(lower=0) + 1.0
        transformed_x_title = f"log [ {original_x_title} + 1 ]"
    else:
        transformed_x_title = original_x_title

    if use_bar_chart:
        order = {y: category_order} if category_order else None
        hover_candidates = (
            "track_name", "Observed Hits", "exact_overlap_query_peaks",
            "fisher_pvalue", "Pval", "FDR_qval", "Ontology", "Organ",
            "broad_organ", "Tissue", "tissue", "Cell_Type", "cell_type",
            "Cell_line", "cell_line", "Factor",
        )
        hover_columns = [
            column for column in hover_candidates
            if column in points.columns and column not in {x, y}
        ]
        figure = px.bar(
            points,
            x=x,
            y=y,
            color=y,
            category_orders=order,
            hover_data=hover_columns,
            orientation="h",
            template="simple_white",
            height=original_height,
            labels={x: transformed_x_title, y: original_y_title},
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )
        figure.update_traces(
            marker=dict(line=dict(color="rgba(0,0,0,0.8)", width=1.3)),
            opacity=0.85,
        )
        positive_values = bool((points[x] > 0).all())
        use_safe_log = use_log_axis and (is_giggle_metric or positive_values)
        category_count = len(category_order or points[y].drop_duplicates().tolist())
        figure.update_layout(
            showlegend=False,
            bargap=0.35,
            font=dict(size=18),
            height=categorical_plot_height(category_count),
        )
        figure.update_xaxes(
            type="log" if use_safe_log else "linear",
            title_text=transformed_x_title,
            tickfont=dict(size=17),
            title_font=dict(size=19),
        )
        figure.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))
        if use_log_axis and not use_safe_log:
            figure.add_annotation(
                x=1, y=1.08, xref="paper", yref="paper", showarrow=False,
                text="Log scale unavailable: values include zero or negative numbers.",
                font=dict(size=13, color="#9F1239"), xanchor="right",
            )
        return figure

    cancer_col = find_column(points, "cancer") if color_mode == "Metadata colors" else None
    if cancer_col:
        normalized = points[cancer_col].astype("string").str.strip().str.lower()
        points["_point_border"] = np.where(
            normalized.isin({"cancer", "yes", "true", "1", "tumor", "tumour"}),
            "Cancer",
            "Non-cancer",
        )
    else:
        points["_point_border"] = "Sample"

    classification_col = find_column(points, "classification") if color_mode == "Metadata colors" else None
    if classification_col:
        classification = points[classification_col].astype("string").str.strip()
        invalid = classification.str.lower().isin({"", "none", "unknown", "nan", "na", "null", "-"})
        points["_point_fill"] = classification.mask(invalid | classification.isna(), "Unclassified")
    else:
        points["_point_fill"] = "Sample"
    points["_point_style"] = points["_point_fill"] + " · " + points["_point_border"]

    split_col = None
    if split_choice == "Cancer status" and find_column(points, "cancer"):
        split_col = "_split_group"
        raw = points[find_column(points, "cancer")].astype("string").str.strip().str.lower()
        points[split_col] = np.where(
            raw.isin({"cancer", "yes", "true", "1", "tumor", "tumour"}), "Cancer", "Non-cancer"
        )
    elif split_choice == "Classification" and find_column(points, "classification"):
        split_col = "_split_group"
        raw = points[find_column(points, "classification")].astype("string").str.strip()
        invalid = raw.str.lower().isin({"", "none", "unknown", "nan", "na", "null", "-"})
        points[split_col] = raw.mask(invalid | raw.isna(), "Unclassified")

    order = {y: category_order} if category_order else None
    figure = px.box(
        points, x=x, y=y, color=split_col or y, category_orders=order,
        points=False, orientation="h", template="simple_white", height=original_height,
    )
    base_traces = list(figure.data)
    for existing_trace in base_traces:
        existing_trace.showlegend = bool(split_col)

    fill_values = sorted(points["_point_fill"].unique().tolist())
    palette = (
        list(get_active_color_scheme()["plot_palette"])
        + px.colors.qualitative.Safe
        + px.colors.qualitative.Bold
    )
    fill_colors = {value: palette[index % len(palette)] for index, value in enumerate(fill_values)}
    if color_mode == "Monochrome":
        fill_colors = {value: "#B8B8B8" for value in fill_values}
    style_colors = {
        style: fill_colors[fill]
        for style, fill in points[["_point_style", "_point_fill"]].drop_duplicates().itertuples(index=False)
    }

    border_colors = {"Cancer": "#8B0000", "Non-cancer": "#000000", "Sample": "#000000"}
    if show_points:
        overlay_color = "_point_style"
        if split_col:
            points["_point_overlay_group"] = points["_point_style"] + " ║ " + points[split_col].astype(str)
            overlay_color = "_point_overlay_group"
        overlay = px.strip(
            points, x=x, y=y, color=overlay_color,
            category_orders=order, orientation="h",
        )
        for trace in overlay.data:
            style_label, split_label = (
                trace.name.rsplit(" ║ ", 1) if split_col else (trace.name, None)
            )
            fill_label, border_label = style_label.rsplit(" · ", 1)
            trace.update(
                marker=dict(color=fill_colors.get(fill_label, "#FFFFFF"), opacity=0.8, size=11,
                            line=dict(color=border_colors.get(border_label, "#000000"), width=2.5)),
                line=dict(width=0), legendgroup=f"point-style-{trace.name}",
                name=trace.name, showlegend=False, hovertemplate=trace.hovertemplate,
            )
            if split_label:
                trace.offsetgroup = split_label
                trace.alignmentgroup = "encode-split"
            figure.add_trace(trace)

    if show_points and classification_col:
        for fill_label in fill_values:
            figure.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(size=11, color=fill_colors[fill_label], opacity=0.8,
                            line=dict(color="#777777", width=1)),
                name=f"Fill: {fill_label}", legendgroup="classification",
                showlegend=True, hoverinfo="skip",
            ))
    if show_points and cancer_col:
        for border_label in ("Cancer", "Non-cancer"):
            figure.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(size=11, color="#FFFFFF", opacity=0.8,
                            line=dict(color=border_colors[border_label], width=2.5)),
                name=f"Border: {border_label}", legendgroup="cancer-status",
                showlegend=True, hoverinfo="skip",
            ))

    foreground_boxes = bool(split_col) or box_layer == "Foreground (20% visible)"
    if foreground_boxes:
        for trace in base_traces:
            if split_col:
                if split_choice == "Cancer status":
                    box_color = border_colors.get(trace.name, "#000000")
                elif split_choice == "Classification":
                    box_color = fill_colors.get(trace.name, "#777777")
                else:
                    box_color = px.colors.qualitative.Plotly[
                        base_traces.index(trace) % len(px.colors.qualitative.Plotly)
                    ]
                if box_color.startswith("#"):
                    red, green, blue = px.colors.hex_to_rgb(box_color)
                else:
                    rgb_values = box_color.removeprefix("rgb(").removesuffix(")").split(",")
                    red, green, blue = (int(float(value.strip())) for value in rgb_values[:3])
                trace.fillcolor = f"rgba({red},{green},{blue},0.50)"
                trace.line.color = f"rgb({red},{green},{blue})"
                trace.opacity = 1.0
                trace.offsetgroup = trace.name
                trace.alignmentgroup = "encode-split"
            else:
                trace.fillcolor = "rgba(110,110,110,0.20)"
            if hasattr(trace, "line"):
                trace.line.width = max(float(trace.line.width or 0), 1.5)
        base_trace_ids = {id(trace) for trace in base_traces}
        point_traces = [trace for trace in figure.data if id(trace) not in base_trace_ids]
        figure.data = tuple(point_traces + base_traces)

    significant_brackets: list[tuple[str, int, float, str, float]] = []
    if split_col:
        display_categories = list(category_order) if category_order else points[y].drop_duplicates().tolist()
        for category, category_df in points.groupby(y, observed=True):
            groups = [(str(name), values[x].dropna()) for name, values in category_df.groupby(split_col)]
            groups = [(name, values) for name, values in groups if len(values) >= min_group_n]
            if len(groups) < 2:
                continue
            significant_index = 0
            for (name_a, values_a), (name_b, values_b) in combinations(groups, 2):
                p_value = mannwhitneyu(values_a, values_b, alternative="two-sided").pvalue
                if p_value >= 0.05:
                    continue
                significant_brackets.append((str(category), significant_index, float(p_value),
                                             f"{name_a} vs {name_b}", float(category_df[x].max())))
                significant_index += 1

        data_min = float(points[x].min())
        data_max = float(points[x].max())
        data_span = max(data_max - data_min, abs(data_max) * 0.1, 1e-9)
        for category, bracket_index, p_value, comparison_label, category_max in significant_brackets:
            bracket_x = category_max + data_span * (0.025 + bracket_index * 0.09)
            cap_x = category_max
            figure.add_shape(type="line", x0=bracket_x, x1=bracket_x, y0=category, y1=category,
                             y0shift=-0.28, y1shift=0.28,
                             line=dict(color="#7F1D1D", width=1.5))
            figure.add_shape(type="line", x0=cap_x, x1=bracket_x, y0=category, y1=category,
                             y0shift=-0.28, y1shift=-0.28,
                             line=dict(color="#7F1D1D", width=1.5))
            figure.add_shape(type="line", x0=cap_x, x1=bracket_x, y0=category, y1=category,
                             y0shift=0.28, y1shift=0.28,
                             line=dict(color="#7F1D1D", width=1.5))
            figure.add_annotation(
                x=bracket_x + data_span * 0.008, y=category, text=f"p={p_value:.2g}", showarrow=False,
                xanchor="left", xshift=5,
                font=dict(size=14, color="#7F1D1D"), hovertext=comparison_label,
            )

        for row_index in range(max(0, len(display_categories) - 1)):
            figure.add_hline(y=row_index + 0.5, line_width=1.25, line_color="rgba(65,65,65,0.38)",
                             layer="below")

    figure.update_layout(
        boxmode="group" if split_col else "overlay",
        boxgap=0.28 if split_col else 0.35,
        boxgroupgap=0.06 if split_col else 0.25,
        showlegend=bool(split_col) or (show_points and color_mode == "Metadata colors"),
        font=dict(size=18),
        legend=dict(title_text="Subgroup / point encoding", font=dict(size=16), title_font=dict(size=17)),
        height=categorical_plot_height(
            len(category_order or points[y].drop_duplicates().tolist()),
            split=bool(split_col),
            has_legend=bool(split_col) or (show_points and color_mode == "Metadata colors"),
        ),
    )
    positive_values = bool((points[x] > 0).all())
    use_safe_log = use_log_axis and (is_giggle_metric or positive_values)
    figure.update_xaxes(
        type="log" if use_safe_log else "linear",
        title_text=transformed_x_title,
        tickfont=dict(size=17), title_font=dict(size=19),
    )
    if significant_brackets:
        data_min = float(points[x].min())
        data_max = float(points[x].max())
        data_span = max(data_max - data_min, abs(data_max) * 0.1, 1e-9)
        furthest_bracket = max(
            category_max + data_span * (0.025 + bracket_index * 0.09)
            for _, bracket_index, _, _, category_max in significant_brackets
        )
        axis_max = max(data_max, furthest_bracket) + data_span * 0.16
        if use_safe_log:
            figure.update_xaxes(range=[np.log10(max(data_min, 1e-9)), np.log10(axis_max)])
        else:
            figure.update_xaxes(range=[data_min - data_span * 0.04, axis_max])
    if use_log_axis and not use_safe_log:
        figure.add_annotation(
            x=1, y=1.08, xref="paper", yref="paper", showarrow=False,
            text="Log scale unavailable: values include zero or negative numbers.",
            font=dict(size=13, color="#9F1239"), xanchor="right",
        )
    figure.update_yaxes(tickfont=dict(size=17), title_font=dict(size=19))
    return figure
