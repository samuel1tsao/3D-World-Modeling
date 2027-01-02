"""Plot sensor returns, camera frustums and boxes in the exploration notebook."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from world_model.geometry import Box3D, Pose, Scene

_BOX_EDGES = np.asarray(Box3D.EDGES)
_POINT_STYLES = {
    "LiDAR returns": ("#477663", 2),
    "Radar detections": ("#be3048", 20),
}


def plot_sensor_scene(scene: Scene, *, pov: Pose | None = None) -> tuple[Figure, Axes3D]:
    """Plot one rig-frame scene, optionally looking along a chosen pose."""
    figure = plt.figure(figsize=(10, 7), layout="constrained")
    axis = figure.add_subplot(projection="3d", proj_type="persp" if pov else "ortho")
    palette = plt.get_cmap("tab10").colors
    plotted = []
    label_colors = {}

    for cloud in scene.points:
        if not len(cloud.xyz_m):
            continue
        fallback = cloud.rgb if cloud.rgb is not None else palette[len(plotted) % len(palette)]
        color, size = _POINT_STYLES.get(cloud.label, (fallback, 8))
        axis.scatter(*cloud.xyz_m.T, color=color, s=size, alpha=0.75, depthshade=False, label=cloud.label)
        plotted.append(cloud.xyz_m)

    for box in (scene.ground_truth_boxes or ()) + scene.boxes:
        color = label_colors.setdefault(box.label, palette[len(label_colors) % len(palette)])
        axis.add_collection3d(Line3DCollection(box.corners_m[_BOX_EDGES], colors=[color], linewidths=1.8))
        if box.name:
            top = box.corners_m.mean(axis=0)
            top[2] = box.corners_m[:, 2].max() + 0.25
            axis.text(*top, box.name, color=color, fontsize=8, ha="center")
        plotted.append(box.corners_m)

    for camera in scene.cameras:
        distance = 25 if camera.label == "Front camera" else 15
        corners = camera.frustum_corners_m(distance)
        position = camera.pose.position_m
        color = "#176b93"
        axis.scatter(*position, color=color, marker="^", s=70, depthshade=False, label=camera.label)
        arrow = camera.pose.direction * min(3.5, distance * 0.3)
        axis.quiver(*position, *arrow, color=color, linewidth=2, arrow_length_ratio=0.2)
        rays = np.stack((np.broadcast_to(position, corners.shape), corners), axis=1)
        axis.add_collection3d(Line3DCollection(rays, colors=[color], linestyles="--", alpha=0.8))
        axis.plot(*corners[[0, 1, 2, 3, 0]].T, color=color, linestyle=":", alpha=0.6)
        plotted.append(np.vstack((position, corners)))

    _set_camera_view(axis, plotted, pov)
    axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=scene.title)
    axis.grid(True)

    handles, labels = axis.get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    for label, color in label_colors.items():
        if label and label not in legend:
            legend[label], = axis.plot([], [], [], color=color, lw=1.8)
    if legend:
        axis.legend(legend.values(), legend.keys(), loc="upper left", fontsize=8)

    return figure, axis


def _set_camera_view(axis: Axes3D, plotted: list[np.ndarray], pov: Pose | None) -> None:
    """Fit the data and convert the optional viewing pose to Matplotlib angles."""
    xyz = np.concatenate(plotted) if plotted else np.array([[-1, -1, -1], [1, 1, 1]])
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    pad = np.maximum((high - low) * 0.06, 0.5) if plotted else np.zeros(3)
    low, high = low - pad, high + pad

    elevation, azimuth, roll = 23, -63, 0
    if pov is not None:
        radius = np.linalg.norm(high - low) / 2
        center = pov.position_m + pov.direction * radius
        half_extent = np.maximum(center - low, high - center)
        low, high = center - half_extent, center + half_extent

        outward = -pov.direction
        horizontal = np.hypot(outward[0], outward[1])
        elevation = np.degrees(np.arctan2(outward[2], horizontal))
        azimuth_radians = np.arctan2(outward[1], outward[0]) if horizontal else 0.0
        azimuth = np.degrees(azimuth_radians)
        right = np.array([-np.sin(azimuth_radians), np.cos(azimuth_radians), 0])
        reference_up = np.cross(outward, right)
        roll = np.degrees(np.arctan2(np.dot(pov.up, right), np.dot(pov.up, reference_up)))

    axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    axis.set_box_aspect(high - low)
    axis.view_init(elev=elevation, azim=azimuth, roll=roll)
