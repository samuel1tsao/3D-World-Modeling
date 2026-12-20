import asyncio
import threading
import unittest
from dataclasses import replace

import numpy as np

from world_model import Box3D
from world_model.__main__ import run_capture
from world_model.adapters import scene_from_sensor_frame
from world_model.geometry.transforms import camera_pose_in_rig, project_points
from world_model.models import BEVFormer, ImageDetection, Predictions, YoloDepthAnything
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.mock_source import mock_sensor_readings


class PredictionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        frames = assemble_sensor_frames(mock_sensor_readings(1))
        self.frame = await anext(frames)
        await frames.aclose()
        self.scenes, self.predictions, self.recorded = [], [], []

    async def capture(self, model, **options):
        async def frames():
            yield self.frame

        await run_capture(frames(), self.recorded.append, self.scenes.append, model=model,
                          handle_predictions=self.predictions.append, **options)

    async def test_image_results_keep_relative_depth_out_of_metric_scene(self):
        images = []
        detection = ImageDetection("car", .9, (1, 2, 6, 8), .75)

        def detect(image):
            images.append(image)
            return [detection]

        await self.capture(YoloDepthAnything(detect))
        self.assertIs(images[0], self.frame.image_rgb)
        self.assertEqual(self.predictions[0].image_detections, (detection,))
        self.assertEqual(self.scenes[0].boxes, ())

    async def test_display_filters_and_annotations_stay_out_of_inference(self):
        label = Box3D.from_center([5, 0, 1], [2, 2, 2], label="annotation")
        prediction = replace(label, label="prediction")
        inputs = []

        def build_scene(frame):
            scene = scene_from_sensor_frame(frame, max_range_m=0.5)
            return replace(scene, boxes=(label,))

        def predict(frame):
            inputs.append((frame, camera_pose_in_rig(frame), threading.current_thread()))
            return [prediction]

        await self.capture(BEVFormer(predict), build_scene=build_scene)
        frame, pose, worker = inputs[0]
        scene = self.scenes[0]
        self.assertIsNot(worker, threading.main_thread())
        self.assertIs(frame, self.recorded[0])
        self.assertIs(frame, self.frame)
        self.assertEqual(scene.boxes, (label,))
        self.assertEqual(len(scene.points[0].xyz_m), 0)
        np.testing.assert_allclose(pose.position_m, scene.cameras[0].pose.position_m)
        np.testing.assert_allclose(frame.raw_lidar_points_xyz_m, [[1, 0, 0]])
        np.testing.assert_allclose(frame.lidar_points_xyz_m, [[1, 0, 2.1]])
        self.assertFalse(frame.raw_lidar_points_xyz_m.flags.writeable)
        pixels, depth = project_points(frame.lidar_points_xyz_m, frame)
        np.testing.assert_allclose(depth, [0.3])
        np.testing.assert_allclose(pixels, [[-0.5 / 0.3, 0]])
        self.assertEqual(self.predictions[0].boxes_in_rig, (prediction,))
        self.assertEqual(self.predictions[0].frame_id, frame.frame_id)

    async def test_blocked_model_skips_only_its_own_pending_frame(self):
        started = threading.Event()
        release = threading.Event()
        recorded_last = threading.Event()
        displayed_last = asyncio.Event()

        def predict(frame):
            if frame.frame_id == "first":
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Inference was never released")
            return []

        def record(frame):
            self.recorded.append(frame.frame_id)
            if frame.frame_id == "last":
                recorded_last.set()

        def display(scene):
            self.scenes.append(scene.title)
            if scene.title == "last":
                displayed_last.set()

        async def frames():
            try:
                yield replace(self.frame, frame_id="first")
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                yield replace(self.frame, frame_id="middle")
                yield replace(self.frame, frame_id="last")
                await asyncio.wait_for(displayed_last.wait(), 2)
                self.assertTrue(await asyncio.to_thread(recorded_last.wait, 2))
                self.assertEqual(self.predictions, [])
            finally:
                release.set()

        await run_capture(frames(), record, display, model=BEVFormer(predict),
                          handle_predictions=self.predictions.append)
        self.assertEqual(self.recorded, ["first", "middle", "last"])
        self.assertEqual(self.scenes[-1], "last")
        self.assertEqual([p.frame_id for p in self.predictions], ["first", "last"])

    async def test_stale_prediction_preserves_scene_and_recording(self):
        class StaleModel:
            def predict(self, frame):
                return Predictions("old-frame", "test")

        with self.assertLogs("world_model.models.consumer", level="ERROR") as logs:
            await self.capture(StaleModel())
        self.assertIn(self.frame.frame_id, logs.output[0])
        self.assertEqual(self.predictions, [])
        self.assertEqual(self.scenes[0].title, self.frame.frame_id)
        self.assertIs(self.recorded[0], self.frame)
