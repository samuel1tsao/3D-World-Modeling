"""Exercise browser replay against a completed nuScenes recording."""

import asyncio
import base64
import hashlib
import json
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from world_model import __main__ as app
from world_model.adapters import load_nuscenes_dataset, read_sensor_frame
from world_model.models.consumer import ModelConsumer
from world_model.recording.recorder import NuScenesRecorder, RECORDING_VERSION
from world_model.sensors.nuscenes_source import read_nuscenes_frames
from world_model.world.builder import WorldBuilder


ROOT = Path(__file__).resolve().parents[1] / "data" / "nuscenes"


def file_hashes(root):
    return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@unittest.skipUnless((ROOT / "v1.0-mini" / "sample.json").is_file(), "nuScenes mini unavailable")
class WebViewerReplayTests(unittest.TestCase):
    def test_recording_opens_and_serves_frames_without_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "recording"
            source = load_nuscenes_dataset(ROOT)
            recorder = NuScenesRecorder(output, source_dataset=source, source_scene="scene-0061")
            asyncio.run(app.run_capture(read_nuscenes_frames(source, "scene-0061", 2),
                                        recorder.write_sensor_frame, lambda scene: None))
            recorder.finish()
            before = file_hashes(output)
            dataset = load_nuscenes_dataset(output, RECORDING_VERSION)
            # Run the real CLI setup, then serve its configured handler on an ephemeral port.
            with patch("world_model.viewer.web_viewer.HTTPServer") as http_server, \
                 patch.object(app, "run_capture") as capture, \
                 patch.object(app, "MatplotlibViewer") as desktop:
                app.main(["--replay", str(output), "--web", "--model", "none",
                          "--max-range", "30", "--lidar-stride", "3"])
                http_server.return_value.__enter__.return_value.serve_forever.assert_called_once_with()
                capture.assert_not_called()
                desktop.assert_not_called()
            handler = http_server.call_args.args[1]
            # Compare against the scene delivered to Matplotlib with inference disabled.
            sensor_frame = read_sensor_frame(dataset, "scene-0061", 1)
            builder = WorldBuilder(max_range_m=30, lidar_stride=3)
            expected = ModelConsumer(model=None, builder=builder).process_frame(sensor_frame)
            with HTTPServer(("127.0.0.1", 0), handler) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}"
                    with urlopen(url + "/") as response:
                        self.assertIn(b"Recording replay", response.read())
                    with urlopen(url + "/api/replay") as response:
                        self.assertEqual(json.load(response)["count"], 2)
                    with urlopen(url + "/api/frame?index=1") as response:
                        frame = json.load(response)
                    self.assertEqual(frame["index"], 1)
                    self.assertEqual(frame["frame_id"], expected.frame_id)
                    self.assertEqual(frame["timestamps"], sensor_frame.capture_timestamps_us)
                    self.assertEqual(frame["range"], 30)
                    for cloud in expected.points:
                        self.assertEqual(frame[cloud.sensor], cloud.xyz_m[:, :2].tolist())
                    self.assertGreater(len(frame["lidar"]), 0)
                    self.assertTrue(base64.b64decode(frame["image"]).startswith(b"\xff\xd8"))
                    with self.assertRaises(HTTPError) as error:
                        urlopen(url + "/api/frame?index=2")
                    self.assertEqual(error.exception.code, 400)
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(url + "/api/replay", headers={"Host": "untrusted.example"}))
                    self.assertEqual(error.exception.code, 403)
                finally:
                    server.shutdown()
                    thread.join()
            self.assertEqual(before, file_hashes(output))

    def test_web_mode_rejects_other_modes(self):
        with self.assertRaisesRegex(SystemExit, "--web requires"):
            app.main(["--capture", "mock", "--web", "--model", "none"])
        with self.assertRaisesRegex(SystemExit, "--web requires"):
            app.main(["--replay", "--web", "--model", "none"], model=object())
