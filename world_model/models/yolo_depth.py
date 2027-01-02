"""Locate front-camera detections in rig coordinates with LiDAR points or metric depth."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from world_model import Box3D, PointCloud, Scene
from world_model.adapters import SensorFrame
from world_model.geometry.transforms import project_points, transform_points

# Pretrained metric depth for the baseline. A folder with fine-tuned weights loads the same way.
PRETRAINED_METRIC_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"

# A camera detection has no 3D size, so each box uses its class's average nuScenes Mini
# annotation size: length along rig X, width along Y and height along Z, in metres.
TYPICAL_SIZE_XYZ_M = {
    "car": (4.62, 1.92, 1.69),
    "truck": (6.50, 2.35, 2.62),
    "bus": (11.15, 2.94, 3.74),
    "motorcycle": (1.95, 0.68, 1.47),
    "bicycle": (1.82, 0.64, 1.39),
    "person": (0.73, 0.68, 1.76),
    # Classes only the nuScenes-trained detector predicts. COCO-trained YOLO never outputs them.
    "trailer": (10.14, 2.28, 3.71),
    "construction_vehicle": (5.57, 2.58, 2.38),
    "barrier": (0.61, 2.32, 1.06),
    "traffic_cone": (0.45, 0.47, 0.78),
}


@dataclass(frozen=True)
class ImageDetection:
    category: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    relative_depth: float | None = None


class YoloLidar:
    def __init__(self, detect_with_depth: Callable[[np.ndarray], Iterable[ImageDetection]]):
        self.detect = detect_with_depth

    def predict(self, frame: SensorFrame) -> Scene | None:
        if not len(frame.lidar_points_xyz_m):
            return None
        detections = self.detect(frame.camera_image.decode_rgb())
        # Relative depth has no metre scale. Use only measured LiDAR returns
        # inside the central half of each detection, leaving the rest unknown.
        points = frame.lidar_points_xyz_m
        pixels, _ = project_points(points, frame)
        selected = np.zeros(len(points), dtype=bool)
        u, v = pixels.T
        for detection in detections:
            left, top, right, bottom = detection.box_xyxy
            dx, dy = (right - left) / 4, (bottom - top) / 4
            selected |= ((u >= left + dx) & (u < right - dx)
                         & (v >= top + dy) & (v < bottom - dy))
        if not selected.any():
            return None
        hits = PointCloud(points[selected], label="Occupied points")
        return Scene(frame_id=frame.frame_id, points=(hits,))


def detection_center_in_camera(detection: ImageDetection, depth_m: np.ndarray,
                               camera_intrinsics: np.ndarray) -> np.ndarray | None:
    """Place the box center pixel at the median depth of the box's inner half, in camera metres."""
    left, top, right, bottom = detection.box_xyxy
    width, height = right - left, bottom - top
    # The inner half keeps background pixels around the box edges out of the median.
    patch = depth_m[int(top + height / 4):int(bottom - height / 4) + 1,
                    int(left + width / 4):int(right - width / 4) + 1]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if patch.size == 0:
        return None
    center_pixel = np.array([(left + right) / 2, (top + bottom) / 2, 1.0])
    # Depth runs along the camera's +Z axis, and this ray has Z = 1, so scaling it gives the point.
    return np.median(patch) * np.linalg.solve(camera_intrinsics, center_pixel)


class YoloMetricDepth:
    """Camera-only inference: a class-sized box at each detection, placed with metric depth."""

    def __init__(self, detect: Callable[[np.ndarray], Iterable[ImageDetection]],
                 estimate_depth: Callable[[np.ndarray], np.ndarray], min_confidence: float = 0.3):
        self.detect = detect  # RGB image -> 2D detections
        self.estimate_depth = estimate_depth  # RGB image -> (height, width) depth in metres
        self.min_confidence = min_confidence

    def predict(self, frame: SensorFrame) -> Scene:
        image_rgb = frame.camera_image.decode_rgb()
        # Only confident detections of classes with a known size become boxes.
        detections = [detection for detection in self.detect(image_rgb)
                      if detection.category in TYPICAL_SIZE_XYZ_M
                      and detection.confidence >= self.min_confidence]
        if not detections:
            # The model ran and found nothing, so the grid still shows, with every cell unknown.
            return Scene(frame_id=frame.frame_id)

        depth_m = self.estimate_depth(image_rgb)
        if depth_m.shape != image_rgb.shape[:2]:
            raise ValueError("Depth map must match the camera image size")
        camera_to_rig = np.linalg.inv(frame.rig_to_camera)
        boxes = []
        for detection in detections:
            center_camera = detection_center_in_camera(detection, depth_m, frame.camera_intrinsics)
            if center_camera is None:
                continue
            center_rig = transform_points(center_camera[None], camera_to_rig)[0]
            # One image gives no heading, so each box faces the vehicle's forward axis.
            boxes.append(Box3D.from_center(center_rig, TYPICAL_SIZE_XYZ_M[detection.category],
                                           label=detection.category))
        return Scene(frame_id=frame.frame_id, boxes=tuple(boxes))


def load_yolo_detector(detector_file: Path) -> Callable[[np.ndarray], Iterable[ImageDetection]]:
    """Load YOLO once and return a function that finds objects in an RGB image."""
    if not detector_file.is_file():
        raise FileNotFoundError(f"Missing YOLO weights: {detector_file}")

    from PIL import Image
    from ultralytics import YOLO

    detector = YOLO(str(detector_file))

    def detect(image: np.ndarray) -> Iterable[ImageDetection]:
        result = detector.predict(Image.fromarray(image), verbose=False)[0]
        for left, top, right, bottom, confidence, category in result.boxes.data.cpu().tolist():
            yield ImageDetection(result.names[int(category)], confidence, (left, top, right, bottom))

    return detect


def load_metric_depth_estimator(depth_model: str | Path) -> Callable[[np.ndarray], np.ndarray]:
    """Load Depth Anything once and return a function that gives per-pixel depth in metres."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(str(depth_model))
    model = AutoModelForDepthEstimation.from_pretrained(str(depth_model)).to(device).eval()

    @torch.no_grad()
    def estimate_depth(image: np.ndarray) -> np.ndarray:
        inputs = processor(images=Image.fromarray(image), return_tensors="pt").to(device)
        depth = model(**inputs).predicted_depth  # (1, h, w) at the model's input resolution
        depth = torch.nn.functional.interpolate(depth[None], size=image.shape[:2],
                                                mode="bicubic", align_corners=False)
        return depth[0, 0].cpu().numpy()

    return estimate_depth


def load_yolo_depth(weights: Path) -> YoloLidar:
    """Only the 2D detections are needed. LiDAR supplies metric depth."""
    return YoloLidar(load_yolo_detector(weights / "yolo11n.pt"))


def load_yolo_metric_depth(detector_file: Path,
                           depth_model: str | Path = PRETRAINED_METRIC_DEPTH_MODEL) -> YoloMetricDepth:
    """Baseline: pretrained YOLO and depth. Retrained: pass the fine-tuned files instead."""
    return YoloMetricDepth(load_yolo_detector(detector_file), load_metric_depth_estimator(depth_model))
