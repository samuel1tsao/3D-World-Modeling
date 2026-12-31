"""Check the web viewer lifecycle independently of capture."""

import unittest
from unittest.mock import patch

from world_model.viewer.viewer_interface import Viewer
from world_model.viewer.playback import ViewerPlayback
from world_model.viewer.web_viewer import WebViewer


class ViewerInterfaceTests(unittest.TestCase):
    def test_web_viewer_starts_only_when_run_and_closes_on_interrupt(self):
        playback = ViewerPlayback(None, "test", 0)
        with patch("world_model.viewer.web_viewer.HTTPServer") as http_server, \
                patch("world_model.__main__.run_capture") as capture:
            web: Viewer = WebViewer(playback, "test", port=0, max_range_m=45, fps=2, mode="replay")
            http_server.assert_not_called()
            server = http_server.return_value.__enter__.return_value
            server.serve_forever.side_effect = KeyboardInterrupt
            web.run()
            capture.assert_not_called()
            server.serve_forever.assert_called_once_with()
            self.assertTrue(playback.closed)
            http_server.return_value.__exit__.assert_called_once()
