"""Metric front-camera reconstruction and a shared rig-frame scene view."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from sensor_frames import BOX_EDGES, project_points, transform_points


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


def reconstruct_camera_scene(frame, detections, relative_depth, stride=8):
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


def display_scene(
    frame, camera_scene=None, bev_result=None, min_bev_score=0.3,
    *, forward_m=45, side_m=16, surface_min_z_m=0.25, surface_max_z_m=5,
):
    """Show the RGB image, metric top-down view, and cropped 3D surfaces."""
    if bev_result is not None and bev_result["frame_id"] != frame.frame_id:
        raise ValueError("BEVFormer predictions belong to a different sample")
    if forward_m <= 0 or side_m <= 0 or surface_max_z_m <= surface_min_z_m:
        raise ValueError("Scene limits must define a positive viewing volume")

    # Show the photo, a map from above, and a 3D view side by side.
    figure = plt.figure(figsize=(14, 10), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=(1.35, 1))
    camera_axis = figure.add_subplot(grid[0, 0])
    map_axis = figure.add_subplot(grid[0, 1])
    surface_axis = figure.add_subplot(grid[1, :], projection="3d", proj_type="persp")
    camera_axis.imshow(frame.image_rgb)
    camera_axis.set(title="Front camera · matched detection IDs")
    camera_axis.set_axis_off()

    # The data counts left as positive, so flip that number on the top-down map to put right on the right.
    map_axis.set(
        title="Top down · near-field sensor returns",
        xlabel="Right of vehicle (m)", ylabel="Forward (m)",
        xlim=(-side_m, side_m), ylim=(0, forward_m), aspect="equal",
    )
    map_axis.set_facecolor("#101820")
    map_axis.grid(color="white", alpha=0.16)
    map_axis.scatter(0, 0, marker="^", s=90, color="white", clip_on=False, zorder=5)

    def in_view(points):
        x, y, z = points.T
        return (x >= 0) & (x <= forward_m) & (np.abs(y) <= side_m) & (z <= surface_max_z_m)

    # Keep the road faint on the map and hide low points in 3D so objects stand out.
    lidar = frame.lidar_points_xyz_m
    lidar = lidar[in_view(lidar)]
    radar = frame.radar_points_xyz_m
    radar = radar[in_view(radar)]
    lidar_above_ground = lidar[lidar[:, 2] >= surface_min_z_m]

    map_axis.scatter(-lidar[:, 1], lidar[:, 0], color="#8fa3b4", s=2, alpha=0.18,
                     label="Gray dots · all LiDAR points")
    map_axis.scatter(-lidar_above_ground[:, 1], lidar_above_ground[:, 0],
                     color="#64c9ee", s=4, alpha=0.8, label="Blue dots · higher LiDAR points")
    map_axis.scatter(-radar[:, 1], radar[:, 0], marker="x", color="#ffb45c",
                     s=36, linewidths=1.2, zorder=4, label="Orange crosses · radar")

    surface_axis.set(
        title=f"Cropped 3D surfaces · {surface_min_z_m:g} to {surface_max_z_m:g} m above rig origin",
        xlabel="Forward (m)", ylabel="Left of vehicle (m)", zlabel="Height (m)",
        xlim=(0, forward_m), ylim=(-side_m, side_m),
        zlim=(min(0, surface_min_z_m), surface_max_z_m),
    )
    surface_axis.set_box_aspect((forward_m, 2 * side_m, surface_max_z_m - min(0, surface_min_z_m)), zoom=1.18)
    # Look from behind and to one side so objects have depth and left matches the photo.
    surface_axis.view_init(elev=19, azim=195)
    lidar_3d = surface_axis.scatter(
        lidar_above_ground[:, 0], lidar_above_ground[:, 1], lidar_above_ground[:, 2],
        c="#58a7c7", s=2, alpha=0.3, depthshade=False,
    )
    surface_keys = [(lidar_3d, "Blue dots · LiDAR measurements")]
    map_keys = []

    # Number each object so you can find it in every view.
    if camera_scene is not None:
        points = camera_scene.points_m
        surface = in_view(points) & (points[:, 2] >= surface_min_z_m)
        points = points[surface]
        colors = np.clip(camera_scene.colors_rgb[surface] ** 0.8, 0, 1)
        if len(points):
            surface_axis.scatter(points[:, 0], points[:, 1], points[:, 2],
                                 c=colors, s=4, depthshade=False)
            photo_key = Line2D([], [], color="#9b765b", marker=".", linestyle="none", markersize=9)
            surface_keys.append((photo_key, "Photo-colored dots · estimated 3D points"))
        map_has_detection = False
        surface_has_detection = False
        for index, detection in enumerate(camera_scene.detections, start=1):
            color = "#ff67c8"
            left, top, right, bottom = detection.box_xyxy
            camera_axis.add_patch(Rectangle((left, top), right - left, bottom - top,
                                            fill=False, edgecolor=color, linewidth=1.2))
            camera_axis.text(left, top, f"{index} {detection.category}", color="white",
                             va="bottom", fontsize=9, clip_on=True,
                             bbox={"facecolor": "#251029", "edgecolor": color, "pad": 2})
            point = detection.position_m
            if not in_view(point[None, :])[0]:
                continue
            x, y, z = point
            marker = dict(ha="center", va="center", fontsize=8, color="#2a1027",
                          bbox={"boxstyle": "circle,pad=0.22", "facecolor": color, "edgecolor": "none"})
            map_axis.text(-y, x, str(index), zorder=6, **marker)
            map_has_detection = True
            if z >= min(0, surface_min_z_m):
                surface_axis.text(x, y, z, str(index), zorder=6, **marker)
                surface_has_detection = True
        detection_key = Line2D([], [], color="#ff67c8", marker="o", linestyle="none")
        if map_has_detection:
            map_keys.append((detection_key, "Pink numbers · YOLO detections"))
        if surface_has_detection:
            surface_keys.append((detection_key, "Pink numbers · YOLO detections"))

    # Use the same box corners to draw an outline on the map and a box in 3D.
    boxes_drawn = False
    for box in bev_result["boxes"] if bev_result is not None else ():
        if box["score"] < min_bev_score:
            continue
        corners = np.asarray(box["corners_m"])
        if not in_view(corners).all():
            continue
        # Pick the four bottom corners to show where the box sits on the map.
        footprint = corners[[0, 3, 7, 4, 0]]
        map_axis.plot(-footprint[:, 1], footprint[:, 0], color="#87ed9e", linewidth=1.5)
        boxes_drawn = True
        for edge in BOX_EDGES:
            x, y, z = corners[list(edge)].T
            surface_axis.plot(x, y, z, color="#258749", linewidth=1.2)

    if boxes_drawn:
        map_keys.append((Line2D([], [], color="#87ed9e"), "Green outlines · BEVFormer detections"))
        surface_keys.append((Line2D([], [], color="#258749"), "Green boxes · BEVFormer detections"))

    map_handles, map_labels = map_axis.get_legend_handles_labels()
    for handle, label in map_keys:
        map_handles.append(handle)
        map_labels.append(label)
    map_axis.legend(map_handles, map_labels, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                    fontsize=8)
    handles, labels = zip(*surface_keys)
    surface_axis.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.77, 0.88), fontsize=9)
    return figure
