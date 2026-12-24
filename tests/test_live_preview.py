"""Exercise the web preview through the capture CLI without sensor hardware."""
import asyncio
import json
import tempfile
import threading
import time
import unittest
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from world_model import Box3D, Scene, __main__ as app
from world_model.sensors.mock_source import mock_sensor_readings


class LivePreviewTests(unittest.TestCase):
    def run_preview(self, source, check, *options, model=None):
        serve = HTTPServer.serve_forever

        def interact(server):
            worker = threading.Thread(target=serve, args=(server, 0.02))
            worker.start()

            def get(path, method="GET"):
                request = Request(f"http://127.0.0.1:{server.server_port}/api/{path}", method=method)
                with urlopen(request, timeout=3) as response:
                    return json.load(response)

            try:
                self.assertEqual(get("viewer")["scene"], source)
                get("live", method="POST")
                check(get)
            finally:
                server.shutdown()
                worker.join(3)

        with tempfile.TemporaryDirectory() as root, patch.object(app, "RECORDING_ROOT", Path(root)), \
             patch.object(HTTPServer, "serve_forever", interact), patch.object(app, "NuScenesRecorder") as recorder:
            args = ["--capture", source, "--web", "--web-port", "0", *options]
            if model is None:
                args.extend(["--model", "none"])
            app.main(args, model=model)
            recorder.assert_not_called()
            self.assertEqual(list(Path(root).iterdir()), [])

    def wait_for(self, get, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = get("latest")
            if condition(result):
                return result
            time.sleep(.02)
        self.fail("Preview did not reach the expected state")

    def test_mock_advances_then_keeps_last_frame(self):
        def check(get):
            self.assertTrue(get("viewer")["live"])
            last = self.wait_for(get, lambda result: result["ended"])
            self.assertIsNone(last["error"])
            self.assertEqual(last["sequence"], 2)
            self.assertEqual(last["timestamps"], {"camera": 500000, "radar": 503000, "lidar": 508000})
            self.assertEqual(last["lidar"], [[1, 0]])
            self.assertEqual(last["radar"], [[3, 0]])
            self.assertTrue(last["image"])
            self.assertNotIn("image", get("latest?since=2"))

        self.run_preview("mock", check, "--count", "2")

    def test_live_world_output_matches_camera_frame(self):
        class TestModel:
            def predict(self, frame):
                self.frame_id = frame.frame_id
                box = Box3D.from_center([5, 0, 1], [2, 2, 2])
                return Scene(frame_id=frame.frame_id, boxes=(box,))

        model = TestModel()

        def check(get):
            result = self.wait_for(get, lambda item: item["ended"])
            self.assertEqual(result["frame_id"], model.frame_id)
            self.assertEqual(len(result["boxes"]), 1)
            self.assertTrue(result["occupied"])
            self.assertGreaterEqual(result["processing_ms"], 0)
            self.assertGreaterEqual(result["age"], 0)

        self.run_preview("mock", check, "--count", "1", model=model)

    def test_idle_live_adapter_is_cancelled_on_shutdown(self):
        closed = threading.Event()

        async def idle():
            try:
                await asyncio.Event().wait()
                yield
            finally:
                closed.set()

        def check(get):
            result = get("latest")
            self.assertFalse(result["ended"])
            self.assertEqual(result["sequence"], 0)
            self.assertNotIn("image", result)

        with patch.object(app, "read_live_sensor_readings", idle):
            self.run_preview("live", check)
        self.assertTrue(closed.wait(1))

    def test_leaving_live_closes_adapter_and_returning_reopens_it(self):
        opened = []
        closed = []

        async def live_readings():
            session = len(opened) + 1
            opened.append(session)
            try:
                async for reading in mock_sensor_readings(1):
                    yield reading
                await asyncio.Event().wait()
            finally:
                closed.append(session)

        def check(get):
            self.wait_for(get, lambda result: result.get("image"))
            self.assertEqual(get("viewer?source=replay")["source"], "replay")
            get("live?source=live", method="DELETE")
            self.assertEqual(closed, [1])
            self.assertTrue(get("latest")["ended"])
            self.assertEqual(opened, [1])  # An in-flight poll can't restart capture.

            self.assertEqual(get("viewer?source=live")["source"], "live")
            get("live?source=live", method="POST")
            second = self.wait_for(get, lambda result: result.get("image"))
            self.assertEqual(second["sequence"], 1)
            self.assertEqual(opened, [1, 2])

        with patch.object(app, "read_live_sensor_readings", live_readings):
            self.run_preview("live", check)
        self.assertEqual(closed, [1, 2])

    def test_device_failure_is_visible_after_last_complete_frame(self):
        async def disconnected():
            async for reading in mock_sensor_readings(1):
                yield reading
            raise OSError("device disconnected")

        def check(get):
            last = self.wait_for(get, lambda result: result["ended"])
            self.assertEqual(last["sequence"], 1)
            self.assertEqual(last["error"], "device disconnected")

        with patch.object(app, "read_live_sensor_readings", disconnected):
            self.run_preview("live", check)

    def test_preview_rejects_recording(self):
        with self.assertRaisesRegex(SystemExit, "cannot write recordings"):
            app.main(["--capture", "mock", "--web", "--model", "none", "--record-to", "unused"])
