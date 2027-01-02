"""Exercise website startup and browser assets independently of capture."""
import unittest
from http.server import HTTPServer
from threading import Thread
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

from world_model.user_interface.frame_requests import FrameRequests
from world_model.user_interface.web_server import serve_website
from world_model.user_interface.website_controls import WebsiteControls


class WebServerTests(unittest.TestCase):
    def setUp(self):
        self.controls = WebsiteControls(
            requests=FrameRequests(), reader=Mock(), default_scene="test", start_frame=0,
            max_range_m=45, fps=2, live_session=Mock(), active_model=Mock(),
        )

    def test_server_starts_only_when_run_and_closes_on_interrupt(self):
        with patch("world_model.user_interface.web_server.HTTPServer") as http_server, \
                patch("world_model.pipeline.frame_pipeline.run_capture") as capture:
            http_server.assert_not_called()
            server = http_server.return_value.__enter__.return_value
            server.serve_forever.side_effect = KeyboardInterrupt
            serve_website(self.controls, port=0)
            capture.assert_not_called()
            server.serve_forever.assert_called_once_with()
            self.assertTrue(self.controls.requests.closed)
            http_server.return_value.__exit__.assert_called_once()

    def test_browser_assets_load_without_opening_a_source(self):
        serve = HTTPServer.serve_forever

        def interact(server):
            worker = Thread(target=serve, args=(server, 0.02))
            worker.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                for path, content_type, marker in (
                    ("/", "text/html", b'src="/static/controls.js"'),
                    ("/static/styles.css", "text/css", b".views"),
                    ("/static/controls.js", "text/javascript", b'from "./scene_renderer.js"'),
                    ("/static/scene_renderer.js", "text/javascript", b"export async function renderScene"),
                ):
                    with urlopen(url + path, timeout=3) as response:
                        self.assertEqual(response.headers.get_content_type(), content_type)
                        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                        self.assertIn(marker, response.read())
                with self.assertRaises(HTTPError) as error:
                    urlopen(url + "/static/web_server.py", timeout=3)
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                worker.join(3)

        with patch.object(HTTPServer, "serve_forever", interact):
            serve_website(self.controls, port=0)
        self.assertEqual(self.controls.reader.mock_calls, [])
        self.assertEqual(self.controls.live_session.mock_calls, [])
