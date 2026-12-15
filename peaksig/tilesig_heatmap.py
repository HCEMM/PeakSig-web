"""Use TileSig's native raster panels in the existing PeakSig heatmap layout."""

import numpy as np


def draw_tilesig_panel(axis, values, cmap, norm):
    """Draw a bounded render of a display matrix without reordering or scaling it."""
    import tilesig as ts
    from matplotlib.colors import to_hex

    n_rows, n_cols = values.shape
    width = max(1, round(axis.bbox.width))
    height = max(1, round(axis.bbox.height))

    def sample_indices(size, pixels):
        steps = min(size, pixels)
        return ((np.arange(steps) + 0.5) * size / steps).astype(np.intp)

    view = values[np.ix_(sample_indices(n_rows, height), sample_indices(n_cols, width))]
    # Plotly's limits (including a diverging midpoint) are retained. The white
    # sentinel prevents TileSig from dropping all-missing gap rows or columns.
    prepared = np.where(np.isfinite(view), np.clip(norm(view), 0, 1), -1).astype(np.float32)
    stops = np.linspace(0, 1, 257)
    palette = ts.colorRamp2(
        [-1, -0.99, *stops], ["#FFFFFF", "#FFFFFF", *(to_hex(cmap(stop)) for stop in stops)],
        space="sRGB", na_col="#FFFFFF",
    )
    dpi = axis.figure.dpi
    native = ts.Heatmap(
        prepared,
        col=palette,
        ordering=None,
        scale="none",
        cluster_rows=False,
        cluster_columns=False,
        show_row_names=False,
        show_column_names=False,
        show_heatmap_legend=False,
        symmetric=False,
        vmin=-1,
        vmax=1,
        use_raster=True,
        raster_resize_mat=False,
        dpi=dpi,
        width_mm=width * 25.4 / dpi,
        height_mm=height * 25.4 / dpi,
    )
    panel = native.to_matplotlib(ax=axis)
    left, top, body_width, body_height = panel.body_bounds
    native_rgb = np.asarray(panel.image.get_array())
    body = native_rgb[
        round(top):round(top + body_height),
        round(left):round(left + body_width),
    ]
    panel.image.remove()
    axis.set_axis_on()
    axis.imshow(
        body,
        extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5),
        aspect="auto",
        interpolation="nearest",
        origin="upper",
    )
    axis.set_xlim(-0.5, n_cols - 0.5)
    axis.set_ylim(n_rows - 0.5, -0.5)
