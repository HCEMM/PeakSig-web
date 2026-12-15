"""Adaptive interactive/static rendering for Plotly heatmaps."""

from __future__ import annotations

import io
import logging
import re
from html import escape, unescape

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from peaksig.plot_styling import apply_black_plot_text


STATIC_HEATMAP_CELL_THRESHOLD = 1_000_000
STATIC_HEATMAP_WARNING = (
    "Warning: due to large size, heatmap is static and not dynamic"
)
_LOG = logging.getLogger(__name__)


def heatmap_cell_count(figure) -> int:
    """Return the combined number of z-cells in a Plotly figure's heatmaps."""
    total = 0
    for trace in getattr(figure, "data", ()):
        if getattr(trace, "type", None) != "heatmap" or trace.z is None:
            continue
        total += int(np.asarray(trace.z).size)
    return total


def _axis_layout(figure, reference: str | None, axis: str):
    reference = reference or axis
    suffix = reference[len(axis):]
    return getattr(figure.layout, f"{axis}axis{suffix}", None)


def _domain(axis_layout) -> tuple[float, float]:
    if axis_layout is None or axis_layout.domain is None:
        return 0.0, 1.0
    return float(axis_layout.domain[0]), float(axis_layout.domain[1])


def _matplotlib_color(value: object) -> str:
    text = str(value).strip()
    match = re.fullmatch(r"rgba?\(([^)]+)\)", text)
    if match:
        components = [float(item.strip()) for item in match.group(1).split(",")]
        red, green, blue = [max(0, min(255, int(round(item)))) for item in components[:3]]
        if len(components) == 4:
            return mcolors.to_hex((red / 255, green / 255, blue / 255, components[3]), keep_alpha=True)
        return mcolors.to_hex((red / 255, green / 255, blue / 255))
    return text


def _trace_colormap(trace):
    scale = getattr(trace, "colorscale", None)
    if not scale:
        return plt.get_cmap("Blues")
    try:
        return mcolors.LinearSegmentedColormap.from_list(
            "peaksig_plotly_heatmap",
            [(float(position), _matplotlib_color(color)) for position, color in scale],
        )
    except (TypeError, ValueError):
        return plt.get_cmap("Blues")


def _plain_plotly_text(value):
    return unescape(re.sub(r"<[^>]*>", "", re.sub(r"<br\s*/?>", "\n", str(value or ""))))


def _draw_column_labels(axis, x_values, x_layout, *, retain_layout):
    positions = np.arange(len(x_values))
    labels = x_values
    if retain_layout and x_layout is not None and x_layout.tickmode == "array" and x_layout.tickvals is not None:
        column_positions = {value: index for index, value in enumerate(x_values)}
        tick_values = x_layout.tickvals
        tick_labels = x_layout.ticktext if x_layout.ticktext is not None else tick_values
        ticks = [(column_positions[value], label) for value, label in zip(tick_values, tick_labels)
                 if value in column_positions]
        positions = [position for position, _ in ticks]
        labels = [label for _, label in ticks]

    on_top = x_layout is None or x_layout.side == "top"
    tick_angle = x_layout.tickangle if x_layout is not None else None
    rotation = -tick_angle if tick_angle is not None else 35  # Plotly's angle convention is reversed.
    rotation = (rotation + 180) % 360 - 180
    if rotation in (0, -180):
        align = "center"
    else:
        align = "left" if on_top == (rotation > 0) else "right"
    if on_top:
        axis.xaxis.tick_top()
    axis.set_xticks(positions)
    axis.set_xticklabels(
        labels, rotation=rotation, rotation_mode="anchor", ha=align,
        va="bottom" if on_top else "top", fontsize=7,
    )
    axis.tick_params(axis="x", length=0, pad=2)


def _draw_context_overlays(figure, output_figure, panels):
    """Retain the row labels, separators and annotation borders."""
    for shape in figure.layout.shapes:
        xref = shape.xref or ""
        yref = shape.yref or ""
        if not xref.endswith(" domain"):
            continue
        if shape.type == "line" and shape.y0 == shape.y1:
            panel = panels.get((xref.split()[0], yref))
            if panel is not None:
                panel[0].axhline(shape.y0, color=shape.line.color or "white", lw=1.2)
        elif shape.type == "rect" and yref.endswith(" domain"):
            panel = panels.get((xref.split()[0], yref.split()[0]))
            if panel is not None:
                axis = panel[0]
                axis.add_patch(Rectangle(
                    (shape.x0, shape.y0), shape.x1 - shape.x0, shape.y1 - shape.y0,
                    transform=axis.transAxes, fill=False, clip_on=False, zorder=4,
                    edgecolor=_matplotlib_color(shape.line.color or "black"),
                    linewidth=0.75 * (shape.line.width if shape.line.width is not None else 1),
                ))

    def display_index(labels, value):
        for i, label in enumerate(labels):
            if value == label:
                return i
        return value if isinstance(value, (int, float)) else None

    for annotation in figure.layout.annotations:
        if annotation.showarrow:
            continue
        xref = annotation.xref or ""
        in_x_domain = xref.endswith(" domain")
        panel = panels.get((xref.split()[0] if in_x_domain else xref, annotation.yref))
        if panel is None:
            continue
        axis, x_labels, y_labels = panel
        text = _plain_plotly_text(annotation.text)
        y = display_index(y_labels, annotation.y)
        if in_x_domain and y is not None:
            axis.annotate(
                text, (annotation.x, y), xycoords=axis.get_yaxis_transform(),
                xytext=(0.75 * (annotation.xshift or 0), 0), textcoords="offset points",
                ha=annotation.xanchor or "center", va="center", annotation_clip=False,
                color=annotation.font.color or "black", fontsize=7, weight="bold",
            )
        elif y is not None:
            x = display_index(x_labels, annotation.x)
            if x is not None:
                axis.text(x, y, text, ha="center", va="center", color=annotation.font.color or "black",
                          fontsize=7, weight="bold")

    title = _plain_plotly_text(figure.layout.title.text)
    if title:
        output_figure.text(0.045, 0.98, title, va="top", fontsize=9, weight="bold")


def _static_heatmap_key(figure) -> str:
    """Build the annotation key without embedding it in the static image."""
    groups = {}
    for trace in figure.data:
        if (trace.type != "scatter" or trace.showlegend is not True
                or not trace.name or not isinstance(trace.marker.color, str)):
            continue
        try:
            color = mcolors.to_hex(_matplotlib_color(trace.marker.color), keep_alpha=True)
        except ValueError:
            continue
        group = trace.legendgroup or ""
        key_title = _plain_plotly_text(trace.legendgrouptitle.text)
        bucket = groups.setdefault(group, {"title": "", "entries": {}})
        if key_title:
            bucket["title"] = key_title
        bucket["entries"][(color, _plain_plotly_text(trace.name))] = None

    sections = []
    for bucket in groups.values():
        if bucket["title"]:
            sections.append(f'<div style="font-weight:600;margin:.55rem 0 .2rem">{escape(bucket["title"])}</div>')
        for color, label in bucket["entries"]:
            sections.append(
                '<div style="display:flex;align-items:flex-start;gap:.45rem;margin:.13rem 0;overflow-wrap:anywhere">'
                f'<span aria-hidden="true" style="background:{color};border:1px solid #a0a7af;'
                'width:.7rem;height:.7rem;flex:none;margin-top:.25rem"></span>'
                f'<span>{escape(label)}</span></div>'
            )
    return "".join(sections)


def _static_plotly_heatmap_png(
    figure,
    *,
    width_pixels: int = 1600,
    height_pixels: int | None = None,
    panel_renderer=None,
    preserve_overlays: bool = False,
) -> bytes:
    """Rasterize Plotly heatmap traces with their subplot domains."""
    traces = [
        trace for trace in getattr(figure, "data", ())
        if getattr(trace, "type", None) == "heatmap" and trace.z is not None
    ]
    if not traces:
        raise ValueError("The figure does not contain a heatmap trace")

    layout_height = getattr(figure.layout, "height", None)
    height_pixels = int(height_pixels or layout_height or 900)
    height_pixels = max(500, min(1800, height_pixels))
    dpi = 160
    output_figure = Figure(
        figsize=(width_pixels / dpi, height_pixels / dpi),
        dpi=dpi,
        facecolor="white",
    )
    FigureCanvasAgg(output_figure)
    largest_trace = max(traces, key=lambda item: np.asarray(item.z).size)
    largest_image = None
    largest_axis = None
    overlay_panels = {}
    retain_layout = panel_renderer is not None or preserve_overlays
    scale_trace = max(
        (trace for trace in traces if trace.showscale is not False),
        key=lambda trace: np.asarray(trace.z).size, default=None,
    ) if retain_layout else largest_trace

    # Leave stable margins around the Plotly paper domains.
    paper_left, paper_right = 0.045, 0.97 if scale_trace is None else 0.91
    paper_bottom, paper_top = 0.08, 0.90 if retain_layout else 0.94
    paper_width = paper_right - paper_left
    paper_height = paper_top - paper_bottom

    for trace in traces:
        values = np.asarray(trace.z) if panel_renderer is not None else np.asarray(trace.z, dtype=np.float32)
        if values.ndim != 2 or values.size == 0:
            continue
        if values.dtype.kind not in "biuf":
            values = values.astype(np.float32)
        x_layout = _axis_layout(figure, getattr(trace, "xaxis", None), "x")
        y_layout = _axis_layout(figure, getattr(trace, "yaxis", None), "y")
        x0, x1 = _domain(x_layout)
        y0, y1 = _domain(y_layout)
        axis = output_figure.add_axes([
            paper_left + x0 * paper_width,
            paper_bottom + y0 * paper_height,
            max(0.005, (x1 - x0) * paper_width),
            max(0.005, (y1 - y0) * paper_height),
        ])

        zmin = getattr(trace, "zmin", None)
        zmax = getattr(trace, "zmax", None)
        zmid = getattr(trace, "zmid", None)
        if zmin is None or zmax is None:
            if values.dtype.kind in "biu":
                zmin = float(values.min()) if zmin is None else zmin
                zmax = float(values.max()) if zmax is None else zmax
            else:
                valid = np.isfinite(values)
                if zmin is None:
                    low = float(np.min(values, where=valid, initial=np.inf))
                    zmin = low if np.isfinite(low) else 0.0
                if zmax is None:
                    high = float(np.max(values, where=valid, initial=-np.inf))
                    zmax = high if np.isfinite(high) else 1.0
        if zmax == zmin:
            zmax = float(zmin) + 1.0
        norm = (
            mcolors.TwoSlopeNorm(vmin=float(zmin), vcenter=float(zmid), vmax=float(zmax))
            if zmid is not None and float(zmin) < float(zmid) < float(zmax)
            else mcolors.Normalize(vmin=float(zmin), vmax=float(zmax))
        )
        cmap = _trace_colormap(trace)
        if panel_renderer is not None:
            panel_renderer(axis, values, cmap, norm)
            image = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        else:
            image = axis.imshow(values, aspect="auto", interpolation="nearest", origin="upper",
                                cmap=cmap, norm=norm, rasterized=True)
        if retain_layout:
            n_rows, n_cols = values.shape
            if trace.xgap and 1 < n_cols <= 64:
                axis.vlines(np.arange(n_cols - 1) + 0.5, -0.5, n_rows - 0.5,
                            colors="#D7DEE6", linewidth=0.35)
            if trace.ygap and 1 < n_rows <= 64:
                axis.hlines(np.arange(n_rows - 1) + 0.5, -0.5, n_cols - 0.5,
                            colors="#D7DEE6", linewidth=0.35)
        for spine in axis.spines.values():
            spine.set_visible(False)

        x_values = list(trace.x) if trace.x is not None else []
        show_x = (
            values.shape[1] <= 25
            and len(x_values) == values.shape[1]
            and (x_layout is None or x_layout.showticklabels is not False)
        )
        if show_x:
            _draw_column_labels(axis, x_values, x_layout, retain_layout=retain_layout)
        else:
            axis.set_xticks([])

        y_values = list(trace.y) if trace.y is not None else []
        overlay_panels[(trace.xaxis or "x", trace.yaxis or "y")] = (axis, x_values, y_values)
        show_y = (
            values.shape[0] <= 50
            and len(y_values) == values.shape[0]
            and (y_layout is None or y_layout.showticklabels is not False)
        )
        if show_y:
            axis.set_yticks(np.arange(values.shape[0]))
            axis.set_yticklabels(y_values, fontsize=7)
            axis.tick_params(axis="y", length=0, pad=2)
        else:
            axis.set_yticks([])

        if trace is scale_trace:
            largest_image = image
            largest_axis = axis

    if largest_image is not None and largest_axis is not None:
        colorbar_axis = output_figure.add_axes([paper_right + 0.02, paper_bottom, 0.012, paper_height])
        colorbar = output_figure.colorbar(largest_image, cax=colorbar_axis)
        colorbar.ax.tick_params(labelsize=7, length=2)
        title = getattr(getattr(scale_trace, "colorbar", None), "title", None)
        title_text = getattr(title, "text", None)
        if title_text:
            bold = re.fullmatch(r"\s*<(b|strong)>.*?</\1>\s*", title_text, re.IGNORECASE | re.DOTALL)
            colorbar.set_label(_plain_plotly_text(title_text).replace("\n", " "),
                               fontsize=8, fontweight="bold" if bold else "normal")
        colorbar.outline.set_linewidth(0.5)

    if retain_layout:
        _draw_context_overlays(figure, output_figure, overlay_panels)

    output = io.BytesIO()
    output_figure.savefig(
        output,
        format="png",
        dpi=dpi,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(output_figure)
    return output.getvalue()


def render_adaptive_heatmap(
    figure,
    *,
    key: str,
    container=None,
    width="stretch",
    threshold: int = STATIC_HEATMAP_CELL_THRESHOLD,
    cache_token: object | None = None,
    prefer_tilesig: bool = False,
) -> bool:
    """Render interactively unless the combined heatmap payload exceeds threshold.

    Returns ``True`` when the static fallback was used.
    """
    host = container if container is not None else st
    cell_count = heatmap_cell_count(figure)
    if cell_count <= int(threshold):
        apply_black_plot_text(figure)
        host.plotly_chart(figure, width=width, key=key)
        return False
    cache_key = f"_peaksig_static_heatmap::{key}"
    token = ("static-label-alignment-v3", prefer_tilesig, cache_token)
    cached = st.session_state.get(cache_key) if cache_token is not None else None
    used_tilesig = False
    if cached is not None and cached.get("token") == token:
        png = cached["png"]
        used_tilesig = cached.get("tilesig", False)
    else:
        apply_black_plot_text(figure)
        png = None
        if prefer_tilesig:
            try:
                from peaksig.tilesig_heatmap import draw_tilesig_panel

                png = _static_plotly_heatmap_png(figure, panel_renderer=draw_tilesig_panel)
                used_tilesig = True
            except ImportError:
                # The locally distributed TileSig wheel is optional.
                pass
            except Exception:
                _LOG.warning("TileSig could not render a static heatmap; using the existing renderer.")
        if png is None:
            png = _static_plotly_heatmap_png(figure, preserve_overlays=prefer_tilesig)
        if cache_token is not None:
            st.session_state[cache_key] = {"token": token, "png": png, "tilesig": used_tilesig}
    key_html = _static_heatmap_key(figure) if used_tilesig else ""
    image_host = host
    if key_html:
        image_host, key_host = host.columns([4, 1], gap="medium")
        key_host.markdown("**Heatmap key**")
        key_host.container(height=360, border=True).markdown(key_html, unsafe_allow_html=True)
    image_host.image(png, width=width)
    image_host.warning(STATIC_HEATMAP_WARNING)
    if used_tilesig:
        image_host.caption("Static heatmap rendered with TileSig.")
    return True
