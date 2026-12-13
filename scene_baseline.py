"""Metric front-camera reconstruction and a shared rig-frame scene view."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from sensor_frames import BOX_EDGES, project_points, transform_points


@dataclass
class LiftedDetection:
    category: str
    confidence: float
    position_m: np.ndarray
    radar_returns: int


@dataclass
class CameraScene:
    points_m: np.ndarray
    colors_rgb: np.ndarray
    detections: list[LiftedDetection]
    calibration_points: int


def reconstruct_camera_scene(frame, detections, relative_depth, stride=8):
    """Fit inverse metric camera Z from LiDAR, then lift pixels and YOLO centers."""
    height, width = frame.image_rgb.shape[:2]
    if relative_depth.shape != (height, width):
        raise ValueError("Depth map must have the camera image's height and width")
    if stride < 1:
        raise ValueError("Pixel stride must be positive")

    pixels, lidar_z = project_points(frame.lidar_points_xyz_m, frame)
    u, v = pixels.T
    visible = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (lidar_z <= 80)
    pixel_index = v[visible].astype(int) * width + u[visible].astype(int)
    # Keep the nearest surface where several LiDAR returns land on one pixel.
    nearest_z = np.full(height * width, np.inf)
    np.minimum.at(nearest_z, pixel_index, lidar_z[visible])
    anchors = np.isfinite(nearest_z) & np.isfinite(relative_depth.ravel())
    score = relative_depth.ravel()[anchors]
    target = 1 / nearest_z[anchors]
    empty = CameraScene(np.empty((0, 3)), np.empty((0, 3)), [], 0)
    if len(score) < 20 or np.ptp(score) <= 1e-6:
        return empty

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

    def lift(pixel_xy, inverse_z):
        rays = np.column_stack((pixel_xy, np.ones(len(pixel_xy)))) @ inv_intrinsics.T
        return transform_points(rays / inverse_z[:, None], camera_to_rig)

    y, x = np.mgrid[:height:stride, :width:stride]
    sampled_score = relative_depth[y, x]
    inverse_z = slope * sampled_score + offset
    valid = (sampled_score >= min_score) & (sampled_score <= max_score)
    valid &= (inverse_z >= 1 / 80) & (inverse_z <= 1)
    points = lift(np.column_stack((x[valid], y[valid])), inverse_z[valid])
    radar_pixels, radar_z = project_points(frame.radar_points_xyz_m, frame)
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
        # Blend corroborating returns as a simple late-fusion heuristic.
        if matching.any():
            depth_m = (depth_m + np.median(radar_z[matching])) / 2
        objects.append(LiftedDetection(
            detection.category, detection.confidence,
            lift(center, np.array([1 / depth_m]))[0], int(matching.sum()),
        ))
    return CameraScene(
        points, frame.image_rgb[y[valid], x[valid]] / 255,
        objects, int(inliers.sum()),
    )


def display_scene(frame, camera_scene=None, bev_result=None, min_bev_score=0.3):
    """Display sensor returns and predictions together in the camera-time ego frame."""
    if bev_result is not None and bev_result["frame_id"] != frame.frame_id:
        raise ValueError("BEVFormer predictions belong to a different sample")
    figure = plt.figure(figsize=(12, 8), layout="constrained")
    axis = figure.add_subplot(projection="3d")
    axis.set(xlabel="Forward (m)", ylabel="Left (m)", zlabel="Up (m)", title="3D sensor scene")
    for points, size, color, label in (
        (frame.lidar_points_xyz_m, 0.5, "steelblue", "LiDAR"),
        (frame.radar_points_xyz_m, 12, "darkorange", "Radar"),
    ):
        axis.scatter(*points.T, s=size, c=color, alpha=0.65, label=label)

    if camera_scene is not None:
        if len(camera_scene.points_m):
            axis.scatter(*camera_scene.points_m.T, c=camera_scene.colors_rgb,
                         s=1, alpha=0.55, label="RGB + calibrated depth")
        for index, detection in enumerate(camera_scene.detections):
            axis.scatter(*detection.position_m, marker="^", c="magenta",
                         label="Lifted YOLO detections" if index == 0 else None)
            axis.text(*detection.position_m, f"{detection.category} · radar {detection.radar_returns}",
                      color="purple", fontsize=7)

    if bev_result is not None:
        boxes = [box for box in bev_result["boxes"] if box["score"] >= min_bev_score]
        for index, box in enumerate(boxes):
            corners = np.asarray(box["corners_m"])
            for edge_index, edge in enumerate(BOX_EDGES):
                axis.plot(*corners[list(edge)].T, color="green", linewidth=1,
                          label="BEVFormer boxes" if index == edge_index == 0 else None)
            axis.text(*corners.mean(axis=0), box["category"], color="green", fontsize=7)

    axis.set_aspect("equal", adjustable="box")
    axis.view_init(elev=28, azim=-125)
    axis.legend(loc="upper right")
    return figure
