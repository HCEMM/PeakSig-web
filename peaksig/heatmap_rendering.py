"""Adaptive interactive/static rendering for Plotly heatmaps."""

from __future__ import annotations

import io
import re

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


STATIC_HEATMAP_CELL_THRESHOLD = 1_000_000
STATIC_HEATMAP_WARNING = (
    "Warning: due to large size, heatmap is static and not dynamic"
)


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


def _static_plotly_heatmap_png(
    figure,
    *,
    width_pixels: int = 1600,
    height_pixels: int | None = None,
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
    output_figure = plt.figure(
        figsize=(width_pixels / dpi, height_pixels / dpi),
        dpi=dpi,
        facecolor="white",
    )
    largest_trace = max(traces, key=lambda item: np.asarray(item.z).size)
    largest_image = None
    largest_axis = None

    # Leave stable margins around the Plotly paper domains.
    paper_left, paper_right = 0.045, 0.91
    paper_bottom, paper_top = 0.08, 0.94
    paper_width = paper_right - paper_left
    paper_height = paper_top - paper_bottom

    for trace in traces:
        values = np.asarray(trace.z, dtype=np.float32)
        if values.ndim != 2 or values.size == 0:
            continue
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
        finite = values[np.isfinite(values)]
        if zmin is None:
            zmin = float(finite.min()) if finite.size else 0.0
        if zmax is None:
            zmax = float(finite.max()) if finite.size else 1.0
        if zmax == zmin:
            zmax = float(zmin) + 1.0
        norm = (
            mcolors.TwoSlopeNorm(vmin=float(zmin), vcenter=float(zmid), vmax=float(zmax))
            if zmid is not None and float(zmin) < float(zmid) < float(zmax)
            else mcolors.Normalize(vmin=float(zmin), vmax=float(zmax))
        )
        image = axis.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            origin="upper",
            cmap=_trace_colormap(trace),
            norm=norm,
            rasterized=True,
        )
        for spine in axis.spines.values():
            spine.set_visible(False)

        x_values = list(trace.x) if trace.x is not None else []
        show_x = (
            values.shape[1] <= 25
            and len(x_values) == values.shape[1]
            and (x_layout is None or x_layout.showticklabels is not False)
        )
        if show_x:
            axis.set_xticks(np.arange(values.shape[1]))
            axis.set_xticklabels(x_values, rotation=35, ha="left", fontsize=7)
            if x_layout is None or getattr(x_layout, "side", None) == "top":
                axis.xaxis.tick_top()
            axis.tick_params(axis="x", length=0, pad=2)
        else:
            axis.set_xticks([])

        y_values = list(trace.y) if trace.y is not None else []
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

        if trace is largest_trace:
            largest_image = image
            largest_axis = axis

    if largest_image is not None and largest_axis is not None:
        colorbar_axis = output_figure.add_axes([0.93, paper_bottom, 0.012, paper_height])
        colorbar = output_figure.colorbar(largest_image, cax=colorbar_axis)
        colorbar.ax.tick_params(labelsize=7, length=2)
        title = getattr(getattr(largest_trace, "colorbar", None), "title", None)
        title_text = getattr(title, "text", None)
        if title_text:
            colorbar.set_label(re.sub(r"<br\s*/?>", " ", str(title_text)), fontsize=8)
        colorbar.outline.set_linewidth(0.5)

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
) -> bool:
    """Render interactively unless the combined heatmap payload exceeds threshold.

    Returns ``True`` when the static fallback was used.
    """
    host = container if container is not None else st
    if heatmap_cell_count(figure) <= int(threshold):
        host.plotly_chart(figure, width=width, key=key)
        return False
    png = _static_plotly_heatmap_png(figure)
    host.image(png, width=width)
    host.warning(STATIC_HEATMAP_WARNING)
    return True
