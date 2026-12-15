"""Lift camera detections and relative depth into the rig frame."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from sensor_frames import project_points, transform_points

if TYPE_CHECKING:
    from image_baseline import ImageDetection
    from sensor_frames import SensorFrame


@dataclass
class LiftedDetection:
    category: str
    box_xyxy: tuple[float, float, float, float]
    position_m: np.ndarray
    radar_returns: int


@dataclass
class CameraScene:
    points_m: np.ndarray
    colors_rgb: np.ndarray
    detections: list[LiftedDetection]
    calibration_points: int


def reconstruct_camera_scene(
    frame: SensorFrame, detections: Iterable[ImageDetection], relative_depth: np.ndarray, stride: int = 8,
) -> CameraScene:
    """Fit inverse metric camera Z from LiDAR, then lift pixels and YOLO centers."""
    height, width = frame.image_rgb.shape[:2]
    if relative_depth.shape != (height, width):
        raise ValueError("Depth map must have the camera image's height and width")
    if stride < 1:
        raise ValueError("Pixel stride must be positive")

    # Match each laser measurement to the model's distance estimate at the same spot in the photo.
    pixels, lidar_z = project_points(frame.lidar_points_xyz_m, frame)
    u, v = pixels.T
    visible = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (lidar_z <= 80)
    pixel_index = v[visible].astype(int) * width + u[visible].astype(int)
    # When several measurements land on the same pixel, use the closest one.
    nearest_z = np.full(height * width, np.inf)
    np.minimum.at(nearest_z, pixel_index, lidar_z[visible])
    anchors = np.isfinite(nearest_z) & np.isfinite(relative_depth.ravel())
    score = relative_depth.ravel()[anchors]
    target = 1 / nearest_z[anchors]
    empty = CameraScene(np.empty((0, 3)), np.empty((0, 3)), [], 0)
    if len(score) < 20 or np.ptp(score) <= 1e-6:
        return empty

    # Use laser measurements to turn model scores into meters and drop large mismatches.
    design = np.column_stack((score, np.ones_like(score)))
    inliers = np.ones(len(score), dtype=bool)
    for _ in range(3):
        slope, offset = np.linalg.lstsq(design[inliers], target[inliers], rcond=None)[0]
        residual = target - (slope * score + offset)
        median = np.median(residual[inliers])
        mad = np.median(np.abs(residual[inliers] - median))
        keep = np.abs(residual - median) <= max(3 * 1.4826 * mad, 0.005)
        if keep.sum() < 20 or np.ptp(score[keep]) <= 1e-6:
            break
        inliers = keep
    slope, offset = np.linalg.lstsq(design[inliers], target[inliers], rcond=None)[0]
    if slope <= 0:
        return empty
    min_score, max_score = score[inliers].min(), score[inliers].max()
    camera_to_rig = np.linalg.inv(frame.rig_to_camera)
    inv_intrinsics = np.linalg.inv(frame.camera_intrinsics)

    # Use each pixel's position and distance to place it in 3D around the car.
    def lift(pixel_xy, inverse_z):
        rays = np.column_stack((pixel_xy, np.ones(len(pixel_xy)))) @ inv_intrinsics.T
        return transform_points(rays / inverse_z[:, None], camera_to_rig)

    # Use every few pixels to draw the scene, keeping distances the laser could check.
    y, x = np.mgrid[:height:stride, :width:stride]
    sampled_score = relative_depth[y, x]
    inverse_z = slope * sampled_score + offset
    valid = (sampled_score >= min_score) & (sampled_score <= max_score)
    valid &= (inverse_z >= 1 / 80) & (inverse_z <= 1)
    points = lift(np.column_stack((x[valid], y[valid])), inverse_z[valid])
    radar_pixels, radar_z = project_points(frame.radar_points_xyz_m, frame)
    # Place each detection in 3D and check for radar hits inside its box at a similar distance.
    objects = []
    for detection in detections:
        score_value = detection.relative_depth
        inverse_z = slope * score_value + offset
        if not (min_score <= score_value <= max_score and 1 / 80 <= inverse_z <= 1):
            continue
        left, top, right, bottom = detection.box_xyxy
        center = np.array([[(left + right) / 2, (top + bottom) / 2]])
        depth_m = 1 / inverse_z
        radar_u, radar_v = radar_pixels.T
        matching = (left <= radar_u) & (radar_u <= right) & (top <= radar_v) & (radar_v <= bottom)
        matching &= np.abs(radar_z - depth_m) <= max(2, 0.15 * depth_m)
        # Average the estimated distance with the middle distance of the matching radar hits.
        if matching.any():
            depth_m = (depth_m + np.median(radar_z[matching])) / 2
        objects.append(LiftedDetection(
            detection.category, detection.box_xyxy,
            lift(center, np.array([1 / depth_m]))[0], int(matching.sum()),
        ))
    return CameraScene(
        points, frame.image_rgb[y[valid], x[valid]] / 255,
        objects, int(inliers.sum()),
    )
