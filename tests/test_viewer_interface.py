"""Check the web viewer lifecycle independently of capture."""

import unittest
from unittest.mock import Mock, patch

from world_model.sensors.recorded_scene_reader import RecordedSceneReader
from world_model.viewer.frame_requests import FrameRequests
from world_model.viewer.web_viewer import WebViewer


class ViewerInterfaceTests(unittest.TestCase):
    def test_web_viewer_starts_only_when_run_and_closes_on_interrupt(self):
        requests = FrameRequests()
        with patch("world_model.viewer.web_viewer.HTTPServer") as http_server, \
                patch("world_model.pipeline.frame_pipeline.run_capture") as capture:
            web = WebViewer(requests, Mock(spec=RecordedSceneReader), "test", port=0, max_range_m=45, fps=2)
            http_server.assert_not_called()
            server = http_server.return_value.__enter__.return_value
            server.serve_forever.side_effect = KeyboardInterrupt
            web.run()
            capture.assert_not_called()
            server.serve_forever.assert_called_once_with()
            self.assertTrue(requests.closed)
            http_server.return_value.__exit__.assert_called_once()
