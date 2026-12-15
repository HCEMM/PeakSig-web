"""Shared visual styling for PeakSig Plotly figures."""

from __future__ import annotations


PLOT_TEXT_COLOR = "#000000"

# Plotly and older PeakSig figures used several dark gray/blue-gray values for
# ordinary labels. Recolor only these neutral text colors so intentional white
# text inside colored cluster strips remains readable.
_NEUTRAL_TEXT_COLORS = {
    "",
    "black",
    "darkgray",
    "darkgrey",
    "gray",
    "grey",
    "#000",
    "#000000",
    "#111",
    "#111111",
    "#111827",
    "#222",
    "#222222",
    "#2a3f5f",
    "#2c3e50",
    "#333",
    "#333333",
    "#334155",
    "#374151",
    "#475569",
    "#4b5563",
    "#506784",
    "#64748b",
    "#6b7280",
    "#777",
    "#777777",
    "#7f8496",
}


def _is_neutral_text_color(color: object) -> bool:
    """Return whether a color represents ordinary neutral plot text."""
    if color is None:
        return True
    return str(color).strip().lower() in _NEUTRAL_TEXT_COLORS


def _style_colorbar(colorbar) -> None:
    """Apply black tick/title text to a Plotly colorbar when present."""
    if colorbar is None:
        return
    try:
        colorbar.tickfont.color = PLOT_TEXT_COLOR
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        colorbar.title.font.color = PLOT_TEXT_COLOR
    except (AttributeError, TypeError, ValueError):
        pass


def _style_neutral_font(font) -> None:
    """Turn an ordinary gray Plotly font black while preserving semantic colors."""
    if font is None:
        return
    try:
        if _is_neutral_text_color(getattr(font, "color", None)):
            font.color = PLOT_TEXT_COLOR
    except (AttributeError, TypeError, ValueError):
        pass


def apply_black_plot_text(figure):
    """Render ordinary Plotly labels in black without changing data colors.

    The function mutates and returns ``figure`` so it can be used either before
    rendering or inline in a ``plotly_chart`` call. Trace-level text is left
    alone because several PeakSig heatmaps deliberately use white text inside
    colored cluster annotation strips.
    """
    if figure is None:
        return figure

    # Snapshot only explicitly configured trace/layout properties. Plotly
    # lazily creates graph objects when attributes such as ``marker.colorbar``
    # are accessed; styling those empty objects can accidentally make a color
    # scale appear on traces that never requested one.
    figure_spec = figure.to_plotly_json()

    figure.update_layout(
        font_color=PLOT_TEXT_COLOR,
        title_font_color=PLOT_TEXT_COLOR,
        legend_font_color=PLOT_TEXT_COLOR,
        legend_title_font_color=PLOT_TEXT_COLOR,
    )
    figure.update_xaxes(
        tickfont_color=PLOT_TEXT_COLOR,
        title_font_color=PLOT_TEXT_COLOR,
    )
    figure.update_yaxes(
        tickfont_color=PLOT_TEXT_COLOR,
        title_font_color=PLOT_TEXT_COLOR,
    )

    for annotation in figure.layout.annotations or ():
        _style_neutral_font(getattr(annotation, "font", None))

    trace_specs = figure_spec.get("data", [])
    for trace, trace_spec in zip(getattr(figure, "data", ()), trace_specs):
        if "colorbar" in trace_spec:
            _style_colorbar(getattr(trace, "colorbar", None))
        marker_spec = trace_spec.get("marker", {})
        if "colorbar" in marker_spec:
            marker = getattr(trace, "marker", None)
            if marker_spec.get("showscale") is True:
                _style_colorbar(
                    getattr(marker, "colorbar", None) if marker is not None else None
                )
            elif marker is not None:
                # Clean figures already touched by the previous implementation,
                # which added empty marker colorbars even when showscale was off.
                marker.colorbar = None
        for font_name in ("textfont", "insidetextfont", "outsidetextfont"):
            if font_name in trace_spec:
                _style_neutral_font(getattr(trace, font_name, None))
        if "legendgrouptitle" in trace_spec:
            legend_group_title = getattr(trace, "legendgrouptitle", None)
            _style_neutral_font(
                getattr(legend_group_title, "font", None)
                if legend_group_title is not None
                else None
            )

    layout_spec = figure_spec.get("layout", {})
    for layout_name, layout_value in layout_spec.items():
        if not layout_name.startswith("coloraxis") or "colorbar" not in layout_value:
            continue
        coloraxis = getattr(figure.layout, layout_name, None)
        _style_colorbar(getattr(coloraxis, "colorbar", None))

    return figure
