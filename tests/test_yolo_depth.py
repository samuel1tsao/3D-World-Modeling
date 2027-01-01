"""Exercise camera-depth geometry without downloading model weights."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.sensor_fixtures import camera_image
from world_model.adapters import SensorFrame
from world_model.models import yolo_depth


class YoloDepthTests(unittest.TestCase):
    def setUp(self):
        self.frame = SensorFrame(
            frame_id="camera-1", reference_timestamp_us=0, capture_timestamps_us={"camera": 0},
            camera_image=camera_image(np.zeros((9, 9, 3), dtype=np.uint8)),
            camera_intrinsics=np.array([[10, 0, 3], [0, 10, 2], [0, 0, 1]]),
            rig_to_camera=np.array([[0, -1, 0, 0], [0, 0, -1, 1], [1, 0, 0, -2], [0, 0, 0, 1]]),
            lidar_points_xyz_m=np.empty((0, 3)), radar_points_xyz_m=np.empty((0, 3)),
        )
        self.car = yolo_depth.ImageDetection("car", .9, (0, 0, 8, 8))

    def test_camera_only_box_uses_inner_median_and_rig_calibration(self):
        depth = np.full((9, 9), 100.0)
        depth[2:7, 2:7] = 10
        depth[4, 4] = 50
        depth[3, 2:6] = [np.nan, np.inf, 0, -1]
        model = yolo_depth.YoloMetricDepth(lambda image: [self.car], lambda image: depth)
        scene = model.predict(self.frame)
        self.assertEqual(scene.frame_id, self.frame.frame_id)
        box, = scene.boxes
        self.assertEqual(box.label, "car")
        # Pixel (4, 4) at 10 m becomes (1, 2, 10) in camera coordinates.
        np.testing.assert_allclose(box.corners_m.mean(axis=0), [12, -1, -1])
        np.testing.assert_allclose(np.ptp(box.corners_m, axis=0), [4.62, 1.92, 1.69])

    def test_detector_and_depth_estimator_share_one_decode(self):
        detect = Mock(return_value=[self.car])
        estimate = Mock(return_value=np.ones((9, 9)))
        model = yolo_depth.YoloMetricDepth(detect, estimate)
        model.predict(self.frame)
        self.assertIs(detect.call_args.args[0], estimate.call_args.args[0])

    def test_no_eligible_detections_skips_depth_estimation(self):
        detections = [yolo_depth.ImageDetection(name, score, (0, 0, 8, 8))
                      for name, score in (("car", .1), ("unknown", .9))]
        estimate = Mock()
        model = yolo_depth.YoloMetricDepth(lambda image: detections, estimate)
        self.assertEqual(model.predict(self.frame).boxes, ())
        estimate.assert_not_called()

    def test_invalid_depth_is_skipped_and_wrong_image_size_is_rejected(self):
        estimate = Mock(side_effect=[np.full((9, 9), np.nan), np.ones((3, 3))])
        model = yolo_depth.YoloMetricDepth(lambda image: [self.car], estimate)
        self.assertEqual(model.predict(self.frame).boxes, ())
        with self.assertRaisesRegex(ValueError, "Depth map"):
            model.predict(self.frame)

    def test_camera_loader_selects_pretrained_or_local_weights(self):
        weights = Path("weights")
        with patch.object(yolo_depth, "load_yolo_detector") as detector, \
                patch.object(yolo_depth, "load_metric_depth_estimator") as estimator:
            model = yolo_depth.load_yolo_metric_depth(weights / "yolo11n.pt")
            self.assertIsInstance(model, yolo_depth.YoloMetricDepth)
            estimator.assert_called_once_with(yolo_depth.PRETRAINED_METRIC_DEPTH_MODEL)
            yolo_depth.load_yolo_metric_depth(weights / "custom.pt", weights / "depth")
            detector.assert_called_with(weights / "custom.pt")
            estimator.assert_called_with(weights / "depth")

    def test_existing_loader_still_uses_lidar_without_depth_weights(self):
        with patch.object(yolo_depth, "load_yolo_detector") as detector, \
                patch.object(yolo_depth, "load_metric_depth_estimator") as estimator:
            model = yolo_depth.load_yolo_depth(Path("weights"))
            self.assertIsInstance(model, yolo_depth.YoloLidar)
            detector.assert_called_once_with(Path("weights/yolo11n.pt"))
            estimator.assert_not_called()
