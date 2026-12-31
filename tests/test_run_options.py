"""Exercise application defaults without starting a camera or requiring a dataset."""
import json
import unittest
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.request import urlopen

from world_model import __main__ as app, config


class StartupTests(unittest.TestCase):
    def test_website_starts_without_opening_sensors_or_loading_a_model(self):
        with (
            patch.object(app, "WebViewer") as viewer,
            patch.object(app, "load_nuscenes_dataset") as load,
            patch.object(app.live_source, "read_camera") as camera,
            patch.multiple(config, WEB_PORT=9876, RECORDINGS_ROOT=Path("example"), FPS=6),
        ):
            app.main()
            viewer.return_value.run.assert_called_once_with()
            settings = viewer.call_args.kwargs
            self.assertEqual(settings["mode"], "replay")
            self.assertEqual(settings["port"], 9876)
            self.assertEqual(settings["recordings_root"], Path("example"))
            self.assertEqual(settings["fps"], 6)
            self.assertEqual(settings["model_selection"].status()["active"], "none")
            load.assert_not_called()
            camera.assert_not_called()

    def test_empty_library_opens_without_a_dataset(self):
        def interact(server):
            server.timeout = 5
            thread = Thread(target=server.handle_request)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/viewer", timeout=5) as response:
                    info = json.load(response)
                self.assertEqual(info["source"], "replay")
                self.assertEqual(info["recordings"], [])
                self.assertEqual(info["count"], 0)
            finally:
                thread.join(6)

        with (
            TemporaryDirectory() as folder,
            patch.multiple(config, WEB_PORT=0, RECORDINGS_ROOT=Path(folder), NUSCENES_ROOT=Path(folder) / "missing"),
            patch.object(HTTPServer, "serve_forever", interact),
        ):
            app.main()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_invalid_config_fails_before_startup(self):
        for setting, value in (("WEB_PORT", 65536), ("WEB_SOURCE", "mock"), ("FPS", 0), ("LIDAR_STRIDE", 0)):
            with self.subTest(setting=setting), patch.object(config, setting, value):
                with self.assertRaisesRegex(ValueError, setting):
                    app.main()

    def test_main_chooses_matplotlib_viewer(self):
        with patch.object(app, "load_nuscenes_dataset") as load, \
                patch.object(app, "scene_frame_count", return_value=4), \
                patch.object(app, "MatplotlibViewer") as viewer:
            with patch.object(config, "STARTUP", "matplotlib"):
                app.main()

        playback, count = viewer.call_args.args
        self.assertIs(playback.dataset, load.return_value)
        self.assertEqual(count, 4)
        self.assertEqual(viewer.call_args.kwargs["start_frame"], config.START_FRAME)
        viewer.return_value.run.assert_called_once_with()
