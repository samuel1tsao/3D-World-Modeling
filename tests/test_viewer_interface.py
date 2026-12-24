"""Check both viewer implementations follow the shared lifecycle."""

import threading
import unittest
from unittest.mock import Mock, patch

from world_model.viewer.viewer_interface import Viewer
from world_model.viewer.matplotlib_viewer import MatplotlibViewer
from world_model.viewer.playback import ViewerPlayback
from world_model.viewer.web_viewer import WebViewer


class ViewerInterfaceTests(unittest.TestCase):
    def test_viewers_start_only_when_run_and_close_on_return(self):
        playback = Mock(spec=ViewerPlayback)
        capture_thread = Mock(spec=threading.Thread)
        read_scene = Mock()
        with patch("world_model.viewer.matplotlib_viewer.SceneViewer") as scene_viewer, \
             patch("world_model.viewer.matplotlib_viewer.plt.show") as show, \
             patch("world_model.viewer.web_viewer.HTTPServer") as http_server:
            desktop: Viewer = MatplotlibViewer(playback, 2, capture_thread, start_frame=0, max_range_m=45, fps=2)
            web: Viewer = WebViewer(read_scene, "scene", 2, 0, port=0, max_range_m=45, fps=2)
            read_scene.assert_not_called()
            scene_viewer.assert_not_called()
            capture_thread.start.assert_not_called()
            http_server.assert_not_called()
            desktop.run()
            scene_viewer.assert_called_once()
            show.assert_called_once_with(block=True)
            playback.close.assert_called_once()
            capture_thread.start.assert_called_once()
            capture_thread.join.assert_called_once()

            server = http_server.return_value.__enter__.return_value
            server.serve_forever.side_effect = KeyboardInterrupt
            web.run()
            server.serve_forever.assert_called_once_with()
            http_server.return_value.__exit__.assert_called_once()

    def test_matplotlib_closes_playback_on_window_error(self):
        playback = Mock(spec=ViewerPlayback)
        capture_thread = Mock(spec=threading.Thread)
        viewer = MatplotlibViewer(playback, 2, capture_thread, start_frame=0, max_range_m=45, fps=2)
        with patch("world_model.viewer.matplotlib_viewer.SceneViewer"), \
             patch("world_model.viewer.matplotlib_viewer.plt.show", side_effect=RuntimeError("window failed")):
            with self.assertRaisesRegex(RuntimeError, "window failed"):
                viewer.run()
        playback.close.assert_called_once()
        capture_thread.join.assert_called_once()
