import unittest
from dataclasses import replace

import numpy as np

from world_model import Box3D, PointCloud, Scene
from world_model.world.world_builder import WorldBuilder
from world_model.adapters import FrameAnnotations
from world_model.models import ImageDetection, YoloLidar
from world_model.sensors.frame_assembly import assemble_sensor_frames
from tests.sensor_fixtures import mock_sensor_readings
from world_model.world.occupancy_rasterizer import rasterize


class GridTests(unittest.TestCase):
    def test_rotated_box_clipping_and_axes(self):
        box = Box3D.from_center((3, -1, 0), (4, 2, 2), yaw_deg=90)
        grid = rasterize(Scene(boxes=(box,)), 4, 1)
        expected = np.zeros((8, 8), dtype=bool)
        expected[6:8, 1:5] = True
        np.testing.assert_array_equal(grid.occupied, expected)
        self.assertFalse(grid.occupied.flags.writeable)
        tilted = Box3D.from_center((0, 0, 0), (6, 1, 2), yaw_deg=45)
        np.testing.assert_array_equal(np.argwhere(rasterize(Scene(boxes=(tilted,)), 4, 1).occupied),
                                      [[2, 2], [3, 3], [4, 4], [5, 5]])

    def test_sparse_grid_boundaries(self):
        points = np.array([[-2, -2], [2, 0], [1.99, -1], [0, -2.1]])
        cloud = PointCloud(np.c_[points, np.zeros(4)])
        grid = rasterize(Scene(points=(cloud,)), 2, 1)
        np.testing.assert_array_equal(np.argwhere(grid.occupied), [[0, 0], [3, 1]])


class InferenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        frames = assemble_sensor_frames(mock_sensor_readings(1))
        self.frame = await anext(frames)
        await frames.aclose()

    async def test_missing_empty_and_stale_labels(self):
        builder = WorldBuilder()
        self.assertIsNone(builder.build(self.frame, None).ground_truth_boxes)
        labels = FrameAnnotations(self.frame.frame_id, [])
        labelled = replace(self.frame, annotations=labels)
        scene = builder.build(labelled, None)
        self.assertEqual(scene.ground_truth_boxes, ())
        self.assertIsNone(scene.occupancy_grid)
        self.assertIsNone(WorldBuilder(include_annotations=False).build(labelled, None).ground_truth_boxes)
        stale = replace(self.frame, annotations=FrameAnnotations("old", []))
        with self.assertLogs("world_model.world.world_builder", level="WARNING"):
            scene = builder.build(stale, Scene(frame_id=self.frame.frame_id))
        self.assertIsNone(scene.ground_truth_boxes)
        self.assertIsNotNone(scene.occupancy_grid)

    async def test_same_geometry_drives_both_views_without_sensor_returns_in_grid(self):
        box = Box3D.from_center([2, 2, 1], [2, 2, 2])
        dots = PointCloud([[-1.5, -1.5, 0]])
        predictions = Scene(frame_id=self.frame.frame_id, boxes=(box,), points=(dots,))
        scene = WorldBuilder(grid_range_m=4, cell_size_m=1).build(self.frame, predictions)
        self.assertEqual(scene.boxes, (box,))
        self.assertIs(scene.points[-1], dots)
        self.assertEqual(len(scene.points), 3)
        self.assertTrue(scene.occupancy_grid.occupied[2, 2])
        self.assertTrue(scene.occupancy_grid.occupied[5:7, 5:7].all())
        self.assertEqual(scene.occupancy_grid.occupied.sum(), 5)

    async def test_image_detection_uses_only_projected_lidar(self):
        points = np.array([[2, 2, 1], [0, 0, 1], [-2, -2, -1]])
        frame = replace(self.frame, rig_to_camera=np.eye(4), camera_intrinsics=np.eye(3),
                        lidar_points_xyz_m=points)
        detection = ImageDetection("car", .9, (0, 0, 4, 4), 100)
        model = YoloLidar(lambda image: [detection])
        predictions = model.predict(frame)
        np.testing.assert_array_equal(predictions.points[0].xyz_m, [[2, 2, 1]])
        scene = WorldBuilder(grid_range_m=4, cell_size_m=1).build(frame, predictions)
        np.testing.assert_array_equal(scene.points[-1].xyz_m, [[2, 2, 1]])
        np.testing.assert_array_equal(np.argwhere(scene.occupancy_grid.occupied), [[6, 6]])
