"""Shared display helpers for PeakSig heatmaps."""

from collections.abc import Iterable, Sequence

import numpy as np
import plotly.graph_objects as go


# ColorBrewer Set3 followed by Pastel2. These muted annotation colors remain
# visually distinct from the saturated Set1/Dark2 palette used for row groups.
_TOP_ANNOTATION_PALETTE = (
    "#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462",
    "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD", "#CCEBC5", "#FFED6F",
    "#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4", "#E6F5C9", "#FFF2AE",
    "#F1E2CC", "#CCCCCC",
)


def top_annotation_colors(count: int) -> list[str]:
    """Return muted colors for heatmap column annotations."""
    count = max(0, int(count))
    return [
        _TOP_ANNOTATION_PALETTE[index % len(_TOP_ANNOTATION_PALETTE)]
        for index in range(count)
    ]


def add_row_group_gaps(
    figure: go.Figure,
    groups: Iterable[object],
    *,
    axis_pairs: Sequence[tuple[int, int]],
    line_color: str = "#FFFFFF",
    line_width: float = 3.0,
) -> go.Figure:
    """Draw a narrow separator wherever adjacent heatmap rows change group.

    The separator is purely visual: matrix values, row ordering, hover records,
    and shared-axis zooming all remain unchanged.
    """
    group_values = np.asarray(list(groups), dtype=object)
    if group_values.size < 2:
        return figure

    boundaries = np.flatnonzero(group_values[1:] != group_values[:-1]) + 0.5
    for boundary in boundaries:
        for x_axis, y_axis in axis_pairs:
            xref = "x domain" if x_axis == 1 else f"x{x_axis} domain"
            yref = "y" if y_axis == 1 else f"y{y_axis}"
            figure.add_shape(
                type="line",
                xref=xref,
                yref=yref,
                x0=0,
                x1=1,
                y0=float(boundary),
                y1=float(boundary),
                line={"color": line_color, "width": line_width},
                layer="above",
            )
    return figure
