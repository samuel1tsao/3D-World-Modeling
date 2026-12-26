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
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from world_model import Box3D, Scene, __main__ as app
from tests.sensor_fixtures import mock_camera_readings


class LivePreviewTests(unittest.TestCase):
    def run_preview(self, check, *options, model=None, recordings=0):
        serve = HTTPServer.serve_forever

        def interact(server):
            worker = threading.Thread(target=serve, args=(server, 0.02))
            worker.start()

            def get(path, method="GET"):
                request = Request(f"http://127.0.0.1:{server.server_port}/api/{path}", method=method)
                with urlopen(request, timeout=3) as response:
                    return json.load(response)

            try:
                self.assertEqual(get("viewer")["scene"], "live")
                get("live", method="POST")
                check(get)
            finally:
                server.shutdown()
                worker.join(3)

        with tempfile.TemporaryDirectory() as root, patch.object(app, "RECORDING_ROOT", Path(root)), \
             patch.object(HTTPServer, "serve_forever", interact), patch.object(app, "NuScenesRecorder") as recorder:
            args = ["--capture", "live", "--web", "--web-port", "0", *options]
            if model is None:
                args.extend(["--model", "none"])
            app.main(args, model=model)
            recorder.assert_not_called()
            self.assertEqual(len(list(Path(root).iterdir())), recordings)

    def test_recording_stops_drains_and_opens_from_saved_recordings(self):
        async def camera_readings():
            async for reading in mock_camera_readings(2):
                yield reading
            await asyncio.Event().wait()

        def check(get):
            self.wait_for(get, lambda frame: frame.get("image"))
            self.assertTrue(get("live-recording", method="POST")["recording_active"])
            self.wait_for(get, lambda frame: frame["sequence"] >= 2 and frame["recording_active"])
            self.assertEqual(get("viewer?source=replay")["recordings"], [])
            with self.assertRaises(HTTPError) as failure:
                get("live?source=live", method="DELETE")
            self.assertEqual(failure.exception.code, 409)
            saved = get("live-recording", method="DELETE")["saved_recording"]
            get("live?source=live", method="DELETE")
            replay = get("viewer?source=replay")
            self.assertEqual((replay["recording"], replay["count"]), (saved, 2))
            frame = get("frame?source=replay&index=1")
            self.assertTrue(frame["image"])
            self.assertEqual(frame["timestamps"], {"camera": 500000})
            self.assertEqual((frame["lidar"], frame["radar"]), ([], []))

        with patch("world_model.sensors.live_source.read_camera", camera_readings):
            self.run_preview(check, recordings=1)

    def wait_for(self, get, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = get("latest")
            if condition(result):
                return result
            time.sleep(.02)
        self.fail("Preview did not reach the expected state")

    def test_live_advances_then_keeps_last_frame(self):
        def check(get):
            self.assertTrue(get("viewer")["live"])
            last = self.wait_for(get, lambda result: result["ended"])
            self.assertIsNone(last["error"])
            self.assertEqual(last["sequence"], 2)
            self.assertEqual(last["timestamps"], {"camera": 500000})
            self.assertEqual(last["lidar"], [])
            self.assertEqual(last["radar"], [])
            self.assertTrue(last["image"])
            self.assertNotIn("image", get("latest?since=2"))

        with patch("world_model.sensors.live_source.read_camera", lambda: mock_camera_readings(2)):
            self.run_preview(check, "--count", "2")

    def test_model_switch_leaves_live_and_mock_capture_running(self):
        camera_opens = []
        load_started = threading.Event()
        release_load = threading.Event()

        async def camera_readings():
            camera_opens.append(True)
            async for reading in mock_camera_readings(None):
                yield reading

        class PredictCar:
            def predict(self, frame):
                box = Box3D.from_center([4, 0, 1], [2, 2, 2], label="car")
                return Scene(frame_id=frame.frame_id, boxes=(box,))

        def load(name):
            if name == "none":
                return None
            if name == "yolo_depth":
                raise SystemExit("Missing fine-tuned depth weights")
            load_started.set()
            if not release_load.wait(5):
                raise TimeoutError("Test did not release the model load")
            return PredictCar()

        def wait_api(get, path, condition):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                result = get(path)
                if condition(result):
                    return result
                time.sleep(.02)
            self.fail(f"{path} did not reach the expected state")

        def select(get, name):
            get(f"model?name={name}", method="POST")
            return wait_api(get, "model", lambda status: status["loading"] is None)

        def check(get):
            self.assertEqual(get("model")["active"], "none")
            first = self.wait_for(get, lambda frame: frame.get("image"))
            self.assertEqual(first["boxes"], [])
            try:
                get("model?name=yolo_depth_baseline", method="POST")
                self.assertTrue(load_started.wait(2))
                self.assertEqual(get("model")["loading"], "yolo_depth_baseline")
                during_load = self.wait_for(get, lambda frame: frame["sequence"] > first["sequence"])
                self.assertEqual(during_load["boxes"], [])
            finally:
                release_load.set()

            status = wait_api(get, "model", lambda value: value["loading"] is None)
            self.assertEqual(status["active"], "yolo_depth_baseline")
            predicted = self.wait_for(get, lambda frame: bool(frame.get("boxes")))
            self.assertGreater(predicted["sequence"], first["sequence"])
            missing = select(get, "yolo_depth")
            self.assertIn("Missing fine-tuned depth weights", missing["error"])
            self.assertEqual(missing["active"], "yolo_depth_baseline")
            self.assertEqual(select(get, "none")["active"], "none")
            self.wait_for(get, lambda frame: frame.get("boxes") == [] and frame["sequence"] > predicted["sequence"])
            self.assertEqual(len(camera_opens), 1)

            get("live?source=live", method="DELETE")
            mock = get("viewer?source=mock")
            self.assertTrue(mock["live"])
            self.assertFalse(mock["recording_controls"])
            get("live?source=mock", method="POST")
            first_mock = wait_api(get, "latest?source=mock", lambda frame: frame.get("image"))
            self.assertTrue(first_mock["lidar"])
            self.assertEqual(first_mock["boxes"], [])
            self.assertEqual(select(get, "yolo_depth_baseline")["active"], "yolo_depth_baseline")
            predicted_mock = wait_api(get, "latest?source=mock", lambda frame: bool(frame.get("boxes")))
            self.assertGreater(predicted_mock["sequence"], first_mock["sequence"])
            self.assertEqual(len(camera_opens), 1)

        with patch("world_model.sensors.live_source.read_camera", camera_readings), \
                patch.object(app, "select_inference_model", side_effect=load):
            self.run_preview(check)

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

        with patch("world_model.sensors.live_source.read_camera", mock_camera_readings):
            self.run_preview(check, "--count", "1", model=model)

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

        with patch("world_model.sensors.live_source.read_camera", idle):
            self.run_preview(check)
        self.assertTrue(closed.wait(1))

    def test_leaving_live_closes_adapter_and_returning_reopens_it(self):
        opened = []
        closed = []

        async def live_readings():
            session = len(opened) + 1
            opened.append(session)
            try:
                async for reading in mock_camera_readings():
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

        with patch("world_model.sensors.live_source.read_camera", live_readings):
            self.run_preview(check)
        self.assertEqual(closed, [1, 2])

    def test_device_failure_is_visible_after_last_complete_frame(self):
        async def disconnected():
            async for reading in mock_camera_readings():
                yield reading
            raise OSError("device disconnected")

        def check(get):
            last = self.wait_for(get, lambda result: result["ended"])
            self.assertEqual(last["sequence"], 1)
            self.assertEqual(last["error"], "device disconnected")

        with patch("world_model.sensors.live_source.read_camera", disconnected):
            self.run_preview(check)

    def test_preview_rejects_recording(self):
        with self.assertRaisesRegex(SystemExit, "cannot write recordings"):
            app.main(["--capture", "live", "--web", "--model", "none", "--record-to", "unused"])
