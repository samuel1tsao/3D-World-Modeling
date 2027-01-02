"""Exercise the web preview through the website without sensor hardware."""
import asyncio
import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from world_model import Box3D, Scene, __main__ as app
from tests.sensor_fixtures import mock_camera_readings, mock_sensor_readings
from world_model.sensors.frame_assembly import assemble_sensor_frames


class LivePreviewTests(unittest.TestCase):
    def run_preview(self, check, *, model=None, recordings=0):
        serve = HTTPServer.serve_forever

        def interact(server):
            worker = threading.Thread(target=serve, args=(server, 0.02))
            worker.start()

            def get(path, method="GET"):
                request = Request(f"http://127.0.0.1:{server.server_port}/api/{path}", method=method)
                with urlopen(request, timeout=3) as response:
                    return json.load(response)

            try:
                self.assertEqual(get("viewer")["source"], "replay")
                self.assertEqual(get("viewer?source=live")["scene"], "live")
                get("live?source=live", method="POST")
                check(get)
            finally:
                server.shutdown()
                worker.join(3)

        with (
            tempfile.TemporaryDirectory() as root,
            patch.multiple(app.config, RECORDINGS_ROOT=Path(root), WEB_PORT=0),
            patch.object(HTTPServer, "serve_forever", interact),
        ):
            app.main(model=model)
            self.assertEqual(len(list(Path(root).iterdir())), recordings)

    def test_live_recording_replays_all_assembled_sensors(self):
        async def frames():
            async for frame in assemble_sensor_frames(mock_sensor_readings(1)):
                yield frame
            await asyncio.Event().wait()

        def check(get):
            for _ in range(2):
                self.wait_for(get, lambda frame: frame.get("image"))
                get("live-recording", method="POST")
                live = self.wait_for(get, lambda frame: frame.get("image") and frame["recording_active"])
                saved = get("live-recording", method="DELETE")["saved_recording"]
                replay = get(f"frame?source=replay&recording={saved}&index=0")
                self.assertEqual(replay["timestamps"], {"camera": 0, "radar": 3000, "lidar": 8000})
                for key in ("radar", "lidar"):
                    self.assertTrue(replay[key])
                    self.assertEqual(replay[key], live[key])

        with patch("world_model.live_capture_session.live_sensor_frames", frames):
            self.run_preview(check, recordings=2)

    def test_live_capture_requires_explicit_source(self):
        def interact(server):
            server.timeout = 3
            worker = threading.Thread(target=server.handle_request)
            worker.start()
            try:
                request = Request(f"http://127.0.0.1:{server.server_port}/api/live", method="POST")
                with self.assertRaises(HTTPError) as failure:
                    urlopen(request, timeout=3)
                self.assertEqual(failure.exception.code, 404)
            finally:
                worker.join(4)

        with (
            patch.object(app.config, "WEB_PORT", 0),
            patch.object(HTTPServer, "serve_forever", interact),
            patch("world_model.sensors.webcam_source.read_camera") as camera,
        ):
            app.main()
            camera.assert_not_called()

    def test_live_recording_uses_configured_spacing_and_resets_on_each_start(self):
        async def camera_readings():
            first = await anext(mock_camera_readings(1))
            for timestamp in (0, 100_000, 250_000, 499_999, 500_000):
                yield replace(first, timestamp_us=timestamp)
            await asyncio.Event().wait()

        def check(get):
            for _ in range(2):
                self.wait_for(get, lambda frame: frame.get("image"))
                get("live-recording", method="POST")
                self.wait_for(get, lambda frame: frame.get("timestamps", {}).get("camera") == 500_000)
                saved = get("live-recording", method="DELETE")["saved_recording"]
                query = f"source=replay&recording={saved}"
                self.assertEqual(get(f"viewer?{query}")["count"], 3)
                for index, expected in enumerate((0, 250_000, 500_000)):
                    replay = get(f"frame?{query}&index={index}")
                    self.assertEqual(replay["timestamps"]["camera"], expected)

        with patch.object(app.config, "RECORDING_INTERVAL_S", 0.25), \
                patch("world_model.sensors.webcam_source.read_camera", camera_readings):
            self.run_preview(check, recordings=2)

    def test_failed_recording_finish_returns_to_preview_without_publishing(self):
        def check(get):
            self.wait_for(get, lambda frame: frame.get("image"))
            get("live-recording", method="POST")
            self.wait_for(get, lambda frame: frame.get("image") and frame["recording_active"])
            with patch("world_model.recording.recording_consumer.RecordingConsumer.finish", side_effect=OSError("disk full")):
                with self.assertRaises(HTTPError) as failure:
                    get("live-recording", method="DELETE")
            self.assertEqual(failure.exception.code, 500)
            self.wait_for(get, lambda frame: frame.get("image") and not frame["recording_active"])
            self.assertEqual(get("viewer?source=replay")["recordings"], [])

        with patch("world_model.sensors.webcam_source.read_camera", lambda: mock_camera_readings(None)):
            self.run_preview(check, recordings=1)  # The incomplete folder stays out of the library.

    def test_shutdown_during_recording_releases_camera_without_restarting_preview(self):
        events = []

        async def camera_readings():
            events.append("open")
            try:
                async for reading in mock_camera_readings(None):
                    yield reading
            finally:
                events.append("close")

        def check(get):
            self.wait_for(get, lambda frame: frame.get("image"))
            get("live-recording", method="POST")
            self.wait_for(get, lambda frame: frame.get("image") and frame["recording_active"])
            # Return while recording so the application has to shut down the active pipeline.

        with patch("world_model.sensors.webcam_source.read_camera", camera_readings), \
                patch("world_model.recording.recording_consumer.RecordingConsumer.finish") as finish:
            self.run_preview(check, recordings=1)
        finish.assert_not_called()
        self.assertEqual(events, ["open", "close", "open", "close"])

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

        with patch("world_model.sensors.webcam_source.read_camera", camera_readings):
            self.run_preview(check, recordings=1)

    def wait_for(self, get, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = get("latest?source=live")
            if condition(result):
                return result
            time.sleep(.02)
        self.fail("Preview did not reach the expected state")

    def test_live_advances_then_keeps_last_frame(self):
        def check(get):
            self.assertTrue(get("viewer?source=live")["live"])
            last = self.wait_for(get, lambda result: result["ended"])
            self.assertIsNone(last["error"])
            self.assertEqual(last["sequence"], 2)
            self.assertEqual(last["timestamps"], {"camera": 500000})
            self.assertEqual(last["lidar"], [])
            self.assertEqual(last["radar"], [])
            self.assertTrue(last["image"])
            self.assertNotIn("image", get("latest?source=live&since=2"))

        with patch("world_model.sensors.webcam_source.read_camera", lambda: mock_camera_readings(2)):
            self.run_preview(check)

    def test_removed_mock_source_is_rejected(self):
        def check(get):
            with self.assertRaises(HTTPError) as response:
                get("viewer?source=mock")
            self.assertEqual(response.exception.code, 400)
            with self.assertRaises(HTTPError) as response:
                get("live?source=mock", method="POST")
            self.assertEqual(response.exception.code, 404)

        with patch("world_model.sensors.webcam_source.read_camera", mock_camera_readings):
            self.run_preview(check)

    def test_model_switch_leaves_live_capture_running(self):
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

        def load(name, weights):
            if name == "none":
                return None
            if name == "yolo_depth_finetuned":
                raise SystemExit("Missing fine-tuned depth weights")
            load_started.set()
            if not release_load.wait(5):
                raise TimeoutError("Test did not release the model load")
            return PredictCar()

        def wait_for_model(get):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = get("model")
                if status["loading"] is None:
                    return status
                time.sleep(.02)
            self.fail("Model load did not finish")

        def select(get, name):
            get(f"model?name={name}", method="POST")
            return wait_for_model(get)

        def check(get):
            self.assertEqual(get("model")["active"], "none")
            first = self.wait_for(get, lambda frame: frame.get("image"))
            self.assertEqual(first["boxes"], [])
            try:
                get("model?name=yolo_depth_baseline", method="POST")
                self.assertTrue(load_started.wait(2))
                self.assertEqual(get("model")["loading"], "yolo_depth_baseline")
                with self.assertRaises(HTTPError) as busy:
                    get("model?name=yolo_lidar", method="POST")
                self.assertEqual(busy.exception.code, 409)
                during_load = self.wait_for(get, lambda frame: frame["sequence"] > first["sequence"])
                self.assertEqual(during_load["boxes"], [])
            finally:
                release_load.set()

            status = wait_for_model(get)
            self.assertEqual(status["active"], "yolo_depth_baseline")
            predicted = self.wait_for(get, lambda frame: bool(frame.get("boxes")))
            self.assertGreater(predicted["sequence"], first["sequence"])
            missing = select(get, "yolo_depth_finetuned")
            self.assertIn("Missing fine-tuned depth weights", missing["error"])
            self.assertEqual(missing["active"], "yolo_depth_baseline")
            self.assertEqual(select(get, "none")["active"], "none")
            self.wait_for(get, lambda frame: frame.get("boxes") == [] and frame["sequence"] > predicted["sequence"])
            self.assertEqual(len(camera_opens), 1)

            # Starting a recording opens a new stream. Switching models must keep that stream.
            get("live-recording", method="POST")
            self.wait_for(get, lambda frame: frame["recording_active"] and frame.get("image"))
            opens_at_record = len(camera_opens)
            select(get, "yolo_depth_baseline")
            self.wait_for(get, lambda frame: frame["recording_active"] and frame.get("boxes"))
            self.assertEqual(len(camera_opens), opens_at_record)
            saved = get("live-recording", method="DELETE")["saved_recording"]
            self.assertEqual(get("viewer?source=replay")["recordings"], [saved])

        with patch("world_model.sensors.webcam_source.read_camera", camera_readings), \
                patch("world_model.models.model_inference.load_model", side_effect=load):
            self.run_preview(check, recordings=1)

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

        with patch("world_model.sensors.webcam_source.read_camera", mock_camera_readings):
            self.run_preview(check, model=model)

    def test_idle_live_adapter_is_cancelled_on_shutdown(self):
        closed = threading.Event()

        async def idle():
            try:
                await asyncio.Event().wait()
                yield
            finally:
                closed.set()

        def check(get):
            result = get("latest?source=live")
            self.assertFalse(result["ended"])
            self.assertEqual(result["sequence"], 0)
            self.assertNotIn("image", result)

        with patch("world_model.sensors.webcam_source.read_camera", idle):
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
            self.assertTrue(get("latest?source=live")["ended"])
            self.assertEqual(opened, [1])  # An in-flight poll can't restart capture.

            self.assertEqual(get("viewer?source=live")["source"], "live")
            get("live?source=live", method="POST")
            second = self.wait_for(get, lambda result: result.get("image"))
            self.assertEqual(second["sequence"], 1)
            self.assertEqual(opened, [1, 2])

        with patch("world_model.sensors.webcam_source.read_camera", live_readings):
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

        with patch("world_model.sensors.webcam_source.read_camera", disconnected):
            self.run_preview(check)
