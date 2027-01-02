import asyncio
import threading
import unittest
from unittest.mock import Mock
from dataclasses import replace

import numpy as np

from world_model import Box3D, Scene
from world_model.pipeline.frame_pipeline import run_capture
from world_model.world.world_builder import WorldBuilder
from world_model.geometry.transforms import camera_pose_in_rig, project_points
from world_model.models import BEVFormer, ImageDetection, YoloLidar
from world_model.sensors.frame_assembly import assemble_sensor_frames
from tests.sensor_fixtures import RecordingProbe, mock_sensor_readings


class PredictionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        frames = assemble_sensor_frames(mock_sensor_readings(1))
        self.frame = await anext(frames)
        await frames.aclose()
        self.scenes, self.recorded = [], []

    async def capture(self, model, **options):
        async def frames():
            yield self.frame

        await run_capture(frames(), RecordingProbe(self.recorded.append), self.scenes.append, model=model, **options)

    async def test_image_results_keep_relative_depth_out_of_metric_scene(self):
        images = []
        detection = ImageDetection("car", .9, (1, 2, 6, 8), .75)

        def detect(image):
            images.append(image)
            return [detection]

        await self.capture(YoloLidar(detect))
        np.testing.assert_array_equal(images[0], self.frame.image_rgb)
        self.assertIsNone(self.scenes[0].occupancy_grid)
        self.assertEqual(self.scenes[0].boxes, ())

    async def test_display_filters_stay_out_of_inference(self):
        label = Box3D.from_center([5, 0, 1], [2, 2, 2], label="annotation")
        prediction = replace(label, label="prediction")
        inputs = []

        def predict(frame):
            inputs.append((frame, camera_pose_in_rig(frame), threading.current_thread()))
            return [prediction]

        await self.capture(BEVFormer(predict), builder=WorldBuilder(max_range_m=0.5))
        frame, pose, worker = inputs[0]
        scene = self.scenes[0]
        self.assertIsNot(worker, threading.main_thread())
        self.assertIs(frame, self.recorded[0])
        self.assertIs(frame, self.frame)
        self.assertEqual(scene.boxes, ())
        self.assertTrue(self.scenes[0].occupancy_grid.occupied.any())
        self.assertEqual(len(scene.points[0].xyz_m), 0)
        np.testing.assert_allclose(pose.position_m, scene.cameras[0].pose.position_m)
        np.testing.assert_allclose(frame.raw_lidar_points_xyz_m, [[1, 0, 0]])
        np.testing.assert_allclose(frame.lidar_points_xyz_m, [[1, 0, 2.1]])
        self.assertFalse(frame.raw_lidar_points_xyz_m.flags.writeable)
        pixels, depth = project_points(frame.lidar_points_xyz_m, frame)
        np.testing.assert_allclose(depth, [0.3])
        np.testing.assert_allclose(pixels, [[-0.5 / 0.3, 0]])
        self.assertEqual(self.scenes[0].frame_id, frame.frame_id)

    async def test_blocked_model_skips_only_its_own_pending_frame(self):
        started = threading.Event()
        release = threading.Event()
        recorded_last = threading.Event()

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

        async def frames():
            try:
                yield replace(self.frame, frame_id="first")
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                yield replace(self.frame, frame_id="middle")
                yield replace(self.frame, frame_id="last")
                self.assertTrue(await asyncio.to_thread(recorded_last.wait, 2))
                self.assertEqual(self.scenes, [])
            finally:
                release.set()

        receiver = Mock()
        await run_capture(frames(), RecordingProbe(record), self.scenes.append, receiver=receiver, model=BEVFormer(predict))
        pairs = [(scene.frame_id, frame.frame_id) for scene, frame, _ in
                 (call.args for call in receiver.receive_scene.call_args_list)]
        self.assertEqual(pairs, [("first", "first"), ("last", "last")])
        self.assertEqual(self.recorded, ["first", "middle", "last"])
        self.assertEqual(self.scenes[-1].frame_id, "last")
        self.assertEqual([scene.frame_id for scene in self.scenes], ["first", "last"])

    async def test_stale_prediction_preserves_scene_and_recording(self):
        class StaleModel:
            def predict(self, frame):
                return Scene(frame_id="old-frame")

        with self.assertLogs("world_model.models.inference_consumer", level="ERROR") as logs:
            await self.capture(StaleModel())
        self.assertIn(self.frame.frame_id, logs.output[0])
        self.assertIsNone(self.scenes[0].occupancy_grid)
        self.assertEqual(self.scenes[0].title, self.frame.frame_id)
        self.assertIs(self.recorded[0], self.frame)
