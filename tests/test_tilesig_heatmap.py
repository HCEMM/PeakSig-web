import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from PIL import Image
from plotly.subplots import make_subplots

from peaksig.heatmap_rendering import (
    _draw_context_overlays,
    _static_heatmap_key,
    _static_plotly_heatmap_png,
    render_adaptive_heatmap,
)
from peaksig.tilesig_heatmap import draw_tilesig_panel

try:
    import tilesig
except ImportError:
    tilesig = None


class TileSigHeatmapTests(unittest.TestCase):
    def test_static_column_labels_anchor_to_cells_and_overlap_title_is_bold(self):
        figure = make_subplots(rows=1, cols=2)
        figure.add_trace(go.Heatmap(z=[[0, 1, 0]], x=[0, 1, 2], showscale=False), row=1, col=1)
        figure.add_trace(go.Heatmap(
            z=[[0, 100]], x=["TTF1", "TP63"], colorbar_title_text="<b>% Overlap</b>",
        ), row=1, col=2)
        figure.update_xaxes(
            side="bottom", tickangle=-45, tickmode="array", tickvals=[0, 2],
            ticktext=["First long sample", "Last long sample"], row=1, col=1,
        )
        figure.update_xaxes(side="bottom", tickangle=-25, row=1, col=2)
        mpl_figures = []
        original_savefig = Figure.savefig

        def capture_figure(fig, *args, **kwargs):
            mpl_figures.append(fig)
            original_savefig(fig, *args, **kwargs)

        renderers = (None, draw_tilesig_panel) if tilesig is not None else (None,)
        for renderer in renderers:
            with self.subTest(renderer=renderer), patch.object(Figure, "savefig", capture_figure):
                png = _static_plotly_heatmap_png(figure, panel_renderer=renderer, preserve_overlays=True)
                self.assertTrue(png.startswith(b"\x89PNG"))
                sample_panel, factor_panel, colorbar_panel = mpl_figures[-1].axes
                for axis, names, positions, rotation in (
                    (sample_panel, ["First long sample", "Last long sample"], [0, 2], 45),
                    (factor_panel, ["TTF1", "TP63"], [0, 1], 25),
                ):
                    labels = axis.get_xticklabels()
                    self.assertEqual([label.get_text() for label in labels], names)
                    for label, position in zip(labels, positions):
                        self.assertEqual(label.get_rotation(), rotation)
                        self.assertEqual(label.get_rotation_mode(), "anchor")
                        self.assertEqual(label.get_ha(), "right")
                        anchor_x = label.get_transform().transform(label.get_position())[0]
                        self.assertAlmostEqual(anchor_x, axis.transData.transform((position, 0))[0])
                self.assertEqual(colorbar_panel.get_ylabel(), "% Overlap")
                self.assertEqual(colorbar_panel.yaxis.label.get_fontweight(), "bold")

    def test_domain_anchored_labels_and_annotation_border(self):
        figure = go.Figure()
        figure.add_annotation(
            xref="x2 domain", yref="y2", x=0, y=1, xanchor="right", xshift=-6,
            text="<b>P2</b>", showarrow=False, font_color="black",
        )
        figure.add_shape(
            type="rect", xref="x2 domain", yref="y2 domain", x0=0, x1=1, y0=0, y1=1,
            line_color="#AAB6C3",
        )
        output = Figure()
        axis = output.add_subplot()
        _draw_context_overlays(figure, output, {("x2", "y2"): (axis, ["A", "B"], [0, 1])})
        self.assertEqual(len(axis.texts), 1)
        self.assertEqual(axis.texts[0].get_text(), "P2")
        self.assertEqual(axis.texts[0].xy, (0, 1))
        self.assertEqual(axis.texts[0].get_ha(), "right")
        self.assertEqual(len(axis.patches), 1)
        self.assertFalse(axis.patches[0].get_fill())
        self.assertEqual((axis.patches[0].get_width(), axis.patches[0].get_height()), (1, 1))

    def test_key_keeps_all_entries_and_escapes_labels(self):
        figure = go.Figure()
        for i in range(145):
            figure.add_trace(go.Scatter(
                x=[None], y=[None], name=f"Organ {i}", marker={"color": "blue"},
                legendgroup="organ", legendgrouptitle_text="Organ", showlegend=True,
            ))
        figure.add_trace(go.Scatter(
            x=[None], y=[None], name="1 & 0", marker={"color": "red"},
            legendgroup="overlap", showlegend=True,
        ))
        key = _static_heatmap_key(figure)
        self.assertIn("Organ 144", key)
        self.assertIn("1 &amp; 0", key)
        self.assertNotIn("more", key)

    def test_interactive_and_missing_optional_dependency(self):
        figure = go.Figure(go.Heatmap(z=[[0, 1]]))
        host = Mock()
        self.assertFalse(render_adaptive_heatmap(figure, key="small", container=host, prefer_tilesig=True))
        host.plotly_chart.assert_called_once()
        with patch.dict("sys.modules", {"tilesig": None}):
            self.assertTrue(
                render_adaptive_heatmap(figure, key="large", container=host, threshold=1, prefer_tilesig=True)
            )
        host.image.assert_called_once()
        host.caption.assert_not_called()

    @unittest.skipIf(tilesig is None, "TileSig wheel is optional")
    def test_native_panel_preserves_values_orientation_and_white_gaps(self):
        figure = Figure(figsize=(3, 2), dpi=100)
        axis = figure.add_axes((0.05, 0.05, 0.9, 0.9))
        cmap = LinearSegmentedColormap.from_list("binary", ["#141414", "#D02020"])
        draw_tilesig_panel(axis, np.array([[0, np.nan, 1], [1, np.nan, 0]]), cmap, Normalize(0, 1))
        rgb = np.asarray(axis.images[0].get_array())
        h, w, _ = rgb.shape
        # TileSig quantizes the continuous mapping to a native color lookup table.
        np.testing.assert_allclose(rgb[h // 4, w // 6], [20, 20, 20], atol=2)
        np.testing.assert_array_equal(rgb[h // 4, w // 2], [255, 255, 255])
        np.testing.assert_allclose(rgb[3 * h // 4, w // 6], [208, 32, 32], atol=2)
        self.assertEqual(axis.get_xlim(), (-0.5, 2.5))
        self.assertEqual(axis.get_ylim(), (1.5, -0.5))

    @unittest.skipIf(tilesig is None, "TileSig wheel is optional")
    def test_native_renderer_composes_large_body_and_annotation(self):
        figure = make_subplots(rows=2, cols=1, row_heights=[0.035, 0.965])
        figure.add_trace(go.Heatmap(z=[[0, 0, 1, 1, 1]], showscale=False), row=1, col=1)
        values = np.ones((200_001, 5), dtype=np.float32)
        values[:, 2] = np.nan
        values[:100_000, :2] = 0
        figure.add_trace(go.Heatmap(z=values, zmin=0, zmax=1, showscale=False), row=2, col=1)
        figure.add_trace(go.Scatter(x=[None], y=[None], name="Target", marker={"color": "red"}, showlegend=True))
        host = Mock()
        image_host, key_host = Mock(), Mock()
        host.columns.return_value = (image_host, key_host)
        self.assertTrue(render_adaptive_heatmap(figure, key="large", container=host, prefer_tilesig=True))
        host.plotly_chart.assert_not_called()
        image_host.caption.assert_called_once_with("Static heatmap rendered with TileSig.")
        key_host.container.assert_called_once_with(height=360, border=True)
        self.assertIn("Target", key_host.container.return_value.markdown.call_args.args[0])
        png = image_host.image.call_args.args[0]
        with Image.open(io.BytesIO(png)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreater(image.width, 500)
            self.assertGreater(image.height, 400)
