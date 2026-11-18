import unittest
from unittest.mock import patch

from peaksig.ui_shell import _to_image_with_retry


class FlakyFigure:
    def __init__(self):
        self.calls = 0

    def to_image(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("The browser seemed to close immediately after starting.")
        return b"image-bytes"


class PermanentFailureFigure:
    def to_image(self, **kwargs):
        raise RuntimeError("Chrome is not installed")


class FigureExportRetryTests(unittest.TestCase):
    @patch("peaksig.ui_shell.time.sleep")
    def test_retries_transient_browser_start_failure(self, sleep):
        figure = FlakyFigure()
        self.assertEqual(_to_image_with_retry(figure), b"image-bytes")
        self.assertEqual(figure.calls, 2)
        sleep.assert_called_once_with(0.5)

    @patch("peaksig.ui_shell.time.sleep")
    def test_does_not_retry_permanent_failure(self, sleep):
        with self.assertRaisesRegex(RuntimeError, "not installed"):
            _to_image_with_retry(PermanentFailureFigure())
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
