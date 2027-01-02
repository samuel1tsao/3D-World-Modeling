"""Exercise browser replay against a completed nuScenes recording."""

import asyncio
import base64
import hashlib
import io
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
from zipfile import ZipFile

import numpy as np

from world_model import Box3D, __main__ as app
from world_model.models import BEVFormer
from world_model.models.yolo_depth import ImageDetection, YoloMetricDepth
from world_model.adapters import load_nuscenes_dataset, read_sensor_frame
from world_model.models.inference_consumer import InferenceConsumer
from world_model.pipeline.frame_pipeline import run_capture
from world_model.recording.nuscenes_recorder import NuScenesRecorder
from world_model.recording.recording_library import RECORDING_VERSION
from world_model.sensors.recorded_scene_reader import RecordedScene
from tests.sensor_fixtures import mock_camera_readings
from world_model.world.world_builder import WorldBuilder


ROOT = Path(__file__).resolve().parents[1] / "data" / "nuscenes"


def file_hashes(root):
    return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@unittest.skipUnless((ROOT / "v1.0-mini" / "sample.json").is_file(), "nuScenes mini unavailable")
class WebsiteControlsTests(unittest.TestCase):
    def test_nuscenes_labels_and_predictions_share_a_frame_but_only_predictions_fill_grid(self):
        prediction = Box3D.from_center([2, 2, 1], [2, 2, 2])
        inputs = []

        def predict(frame):
            inputs.append(frame)
            return [prediction]

        def interact(server):
            server.timeout = 5
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/api/frame?source=nuscenes&index=0"
                with urlopen(url, timeout=5) as response:
                    result = json.load(response)
            finally:
                thread.join()
            self.assertEqual(result["frame_id"], inputs[0].frame_id)
            self.assertIsNone(inputs[0].annotations)
            self.assertGreater(len(result["ground_truth_boxes"]), 0)
            self.assertEqual(result["boxes"], [[prediction.corners_m[[a, b], :2].tolist()
                                                for a, b in prediction.EDGES]])
            # A single 2 m square prediction at 0.25 m resolution.
            self.assertEqual(len(result["occupied"]), 64)

        with patch.object(HTTPServer, "serve_forever", interact), patch.object(app.config, "WEB_PORT", 0):
            app.main(model=BEVFormer(predict))

    def test_model_switch_reprocesses_nuscenes_and_saved_frames(self):
        serve = HTTPServer.serve_forever

        def detect(image):
            height, width = image.shape[:2]
            return [ImageDetection("car", 0.9, (width / 4, height / 4, 3 * width / 4, 3 * height / 4))]

        model = YoloMetricDepth(detect, lambda image: np.full(image.shape[:2], 10.0, dtype=np.float32))

        def interact(server):
            worker = threading.Thread(target=serve, args=(server, .02))
            worker.start()
            url = f"http://127.0.0.1:{server.server_port}/api/"

            def get(path, method="GET"):
                with urlopen(Request(url + path, method=method), timeout=5) as response:
                    return json.load(response)

            def select(name):
                status = get(f"model?name={name}", method="POST")
                deadline = time.monotonic() + 5
                while status["loading"] and time.monotonic() < deadline:
                    time.sleep(.02)
                    status = get("model")
                self.assertEqual(status["active"], name)
                self.assertIsNone(status["error"])

            try:
                with self.assertRaises(HTTPError) as invalid:
                    get("model?name=unknown", method="POST")
                self.assertEqual(invalid.exception.code, 400)
                with self.assertRaises(HTTPError) as forbidden:
                    urlopen(Request(url + "model?name=none", method="POST", headers={"Origin": "https://other.example"}))
                self.assertEqual(forbidden.exception.code, 403)
                status = get("model")
                self.assertEqual(status["active"], "none")
                self.assertCountEqual(status["options"], ("none", "yolo_depth_baseline", "yolo_depth_finetuned", "yolo_lidar"))
                frame_url = "frame?source=nuscenes&scene=scene-0061&index=1"
                before = get(frame_url)
                self.assertEqual(before["boxes"], [])
                self.assertTrue(before["ground_truth_boxes"])
                select("yolo_depth_baseline")
                after = get(frame_url)
                self.assertEqual(after["frame_id"], before["frame_id"])
                self.assertEqual(len(after["boxes"]), 1)
                self.assertTrue(after["occupied"])
                saved = get("frame?source=replay&index=0")
                self.assertEqual(len(saved["boxes"]), 1)
                select("none")
                replay = get("frame?source=replay&index=0")
                self.assertEqual(replay["frame_id"], saved["frame_id"])
                self.assertEqual(replay["boxes"], [])
                cleared = get(frame_url)
                self.assertEqual(cleared["frame_id"], before["frame_id"])
                self.assertEqual(cleared["boxes"], [])
            finally:
                server.shutdown()
                worker.join(5)

        with tempfile.TemporaryDirectory() as folder, patch.object(HTTPServer, "serve_forever", interact), \
                patch("world_model.models.model_loader.load_yolo_metric_depth", return_value=model):
            output = Path(folder) / "2026_12_23_100001"
            source = load_nuscenes_dataset(ROOT)
            recorder = NuScenesRecorder(output, source_dataset=source, source_scene="scene-0061")
            recorder.write_sensor_frame(read_sensor_frame(source, "scene-0061", 0))
            recorder.finish()
            before = file_hashes(Path(folder))
            with patch.multiple(app.config, WEB_PORT=0, RECORDINGS_ROOT=Path(folder)):
                app.main()
            self.assertEqual(file_hashes(Path(folder)), before)

    def test_web_sources_download_and_confirmed_deletion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "2026_12_23_100001"
            older = root / "2026_12_23_100000"
            (root / "2026_12_23_100002").mkdir()  # Capture has started but not finished.
            source = load_nuscenes_dataset(ROOT)
            recorder = NuScenesRecorder(output, source_dataset=source, source_scene="scene-0061")
            scene = RecordedScene(source, "scene-0061")
            asyncio.run(run_capture(scene.read_frames(count=3),
                                    recorder.write_sensor_frame, lambda scene: None))
            recorder.finish()
            previous = NuScenesRecorder(older, source_dataset=source, source_scene="scene-0061")
            asyncio.run(run_capture(scene.read_frames(count=1),
                                    previous.write_sensor_frame))
            previous.finish()
            before = file_hashes(output)
            older_before = file_hashes(older)
            dataset = load_nuscenes_dataset(output, RECORDING_VERSION)
            # Compare the browser response with the inference consumer output when inference is disabled.
            sensor_frame = read_sensor_frame(dataset, "scene-0061", 1)
            first_us = read_sensor_frame(dataset, "scene-0061", 0).reference_timestamp_us
            last_us = read_sensor_frame(dataset, "scene-0061", 2).reference_timestamp_us
            builder = WorldBuilder(max_range_m=30, lidar_stride=3)
            expected = InferenceConsumer(model=None, builder=builder).process_frame(sensor_frame)
            serve = HTTPServer.serve_forever

            def interact(server):
                thread = threading.Thread(target=serve, args=(server, .02))
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}"
                    with urlopen(url + "/") as response:
                        page = response.read()
                    with urlopen(url + "/static/controls.js") as response:
                        self.assertIn(b"Scene playback", response.read())
                    self.assertIn(b"Predicted occupancy", page)
                    self.assertIn(b"Download recording (ZIP)", page)
                    with urlopen(url + "/api/viewer") as response:
                        info = json.load(response)
                    self.assertEqual((info["count"], info["start"]), (3, 1))
                    self.assertEqual(info["duration_us"], last_us - first_us)
                    self.assertTrue(info["download_recording"])
                    self.assertEqual(info["recordings"], [output.name, older.name])
                    with urlopen(url + "/recording.zip", timeout=10) as response:
                        self.assertEqual(response.headers["Content-Type"], "application/zip")
                        self.assertIn("attachment", response.headers["Content-Disposition"])
                        payload = response.read()
                    extracted = Path(folder) / "extracted"
                    with ZipFile(io.BytesIO(payload)) as archive:
                        archive.extractall(extracted)
                    self.assertEqual(before, file_hashes(extracted))
                    reopened = load_nuscenes_dataset(extracted, RECORDING_VERSION)
                    self.assertEqual(read_sensor_frame(reopened, "scene-0061", 1).frame_id, expected.frame_id)
                    with urlopen(url + "/api/frame?index=1") as response:
                        frame = json.load(response)
                    self.assertEqual(frame["index"], 1)
                    self.assertEqual(frame["elapsed_us"], sensor_frame.reference_timestamp_us - first_us)
                    self.assertEqual(frame["frame_id"], expected.frame_id)
                    self.assertIsNone(frame["ground_truth_boxes"])
                    self.assertEqual(frame["boxes"], [])
                    self.assertEqual(frame["timestamps"], sensor_frame.capture_timestamps_us)
                    self.assertEqual(frame["range"], 30)
                    for cloud in expected.points:
                        self.assertEqual(frame[cloud.sensor], cloud.xyz_m[:, :2].tolist())
                    self.assertGreater(len(frame["lidar"]), 0)
                    self.assertGreaterEqual(frame["processing_ms"], 0)
                    for index in (2, 0, 1, 1):
                        with urlopen(url + f"/api/frame?index={index}", timeout=5) as response:
                            result = json.load(response)
                        expected_frame = read_sensor_frame(dataset, "scene-0061", index)
                        self.assertEqual(result["frame_id"], expected_frame.frame_id)
                        self.assertEqual(result["elapsed_us"], expected_frame.reference_timestamp_us - first_us)
                    self.assertEqual(frame["image_mime"], "image/jpeg")
                    self.assertEqual(base64.b64decode(frame["image"]), sensor_frame.camera_image.data)
                    with urlopen(url + f"/api/viewer?recording={older.name}") as response:
                        selected = json.load(response)
                    self.assertEqual((selected["count"], selected["start"], selected["duration_us"]), (1, 0, 0))
                    with urlopen(url + f"/api/frame?index=0&recording={older.name}", timeout=5) as response:
                        selected_frame = json.load(response)
                    self.assertEqual(selected_frame["frame_id"], read_sensor_frame(dataset, "scene-0061", 0).frame_id)
                    with urlopen(url + f"/recording.zip?recording={older.name}", timeout=10) as response:
                        with ZipFile(io.BytesIO(response.read())) as archive:
                            hashes = {Path(name): hashlib.sha256(archive.read(name)).hexdigest()
                                      for name in archive.namelist()}
                    self.assertEqual(hashes, older_before)
                    with urlopen(url + "/api/frame?index=2", timeout=5) as response:
                        self.assertEqual(json.load(response)["index"], 2)
                    with self.assertRaises(HTTPError) as error:
                        urlopen(url + "/api/viewer?recording=..%2Foutside", timeout=5)
                    self.assertEqual(error.exception.code, 404)
                    with self.assertRaises(HTTPError) as error:
                        urlopen(url + "/api/frame?index=3")
                    self.assertEqual(error.exception.code, 400)
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(url + "/api/replay", headers={"Host": "untrusted.example"}))
                    self.assertEqual(error.exception.code, 403)
                    with urlopen(Request(url + "/api/viewer", headers={"Host": "127.0.0.1:8769"})) as response:
                        self.assertEqual(json.load(response)["source"], "replay")
                    with urlopen(url + "/api/viewer?source=nuscenes&scene=scene-0061", timeout=10) as response:
                        nuscenes = json.load(response)
                    self.assertIn("scene-0061", nuscenes["scenes"])
                    self.assertGreater(nuscenes["count"], 3)
                    self.assertFalse(nuscenes["download_recording"])
                    with urlopen(url + "/api/frame?source=nuscenes&scene=scene-0061&index=3", timeout=5) as response:
                        self.assertEqual(json.load(response)["index"], 3)
                    with urlopen(Request(url + "/api/live?source=live", method="POST"), timeout=5):
                        pass
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        with urlopen(url + "/api/latest?source=live", timeout=5) as response:
                            live = json.load(response)
                        if live.get("image"):
                            break
                        time.sleep(.02)
                    self.assertEqual(live["image_mime"], "image/png")
                    self.assertTrue(base64.b64decode(live["image"]).startswith(b"\x89PNG"))
                    self.assertIsNone(live["ground_truth_boxes"])
                    self.assertEqual(before, file_hashes(output))
                    self.assertEqual(older_before, file_hashes(older))
                    delete_url = url + f"/api/recording?recording={older.name}"
                    for headers, status in [
                        ({}, 400),
                        ({"X-Confirm-Delete": older.name, "Origin": "https://other.example"}, 403),
                    ]:
                        with self.assertRaises(HTTPError) as error:
                            urlopen(Request(delete_url, method="DELETE", headers=headers), timeout=5)
                        self.assertEqual(error.exception.code, status)
                        self.assertTrue(older.is_dir())
                    with urlopen(Request(delete_url, method="DELETE",
                                         headers={"X-Confirm-Delete": older.name}), timeout=5) as response:
                        self.assertEqual(json.load(response)["deleted"], older.name)
                    self.assertFalse(older.exists())
                    with self.assertRaises(HTTPError) as error:
                        urlopen(url + f"/recording.zip?recording={older.name}", timeout=5)
                    self.assertEqual(error.exception.code, 404)
                    with urlopen(url + "/api/viewer?source=replay", timeout=5) as response:
                        remaining = json.load(response)
                    self.assertEqual(remaining["recordings"], [output.name])
                    self.assertEqual(remaining["count"], 3)
                    self.assertEqual(before, file_hashes(output))
                    with urlopen(Request(url + f"/api/recording?recording={output.name}", method="DELETE",
                                         headers={"X-Confirm-Delete": output.name}), timeout=5):
                        pass
                    with urlopen(url + "/api/viewer?source=replay", timeout=5) as response:
                        empty = json.load(response)
                    self.assertEqual((empty["count"], empty["recordings"]), (0, []))
                    self.assertFalse(empty["download_recording"])
                finally:
                    server.shutdown()
                    thread.join()

            with patch.object(HTTPServer, "serve_forever", interact), \
                    patch("world_model.pipeline.frame_pipeline.write_sensor_frames") as writer, \
                    patch("world_model.sensors.webcam_source.read_camera", mock_camera_readings):
                with patch.multiple(app.config, RECORDINGS_ROOT=root, WEB_PORT=0, START_FRAME=1,
                                    FPS=8, MAX_RANGE_M=30, LIDAR_STRIDE=3):
                    app.main()
                writer.assert_not_called()
            self.assertFalse(output.exists())
            self.assertTrue((root / "2026_12_23_100002").is_dir())
