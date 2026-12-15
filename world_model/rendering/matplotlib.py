"""Matplotlib implementation of the per-object drawing operations."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from world_model.geometry import Box3D, Camera, PointCloud, Pose

from .interface import BoxStyle, CameraStyle, PointStyle

_BOX_EDGES = np.asarray(Box3D.EDGES)


class MatplotlibDrawingBackend:
    """Draw a scene into a Matplotlib 3D axis.

    Pass an existing `axis` to redraw frames in place (e.g. frame-by-frame playback).
    With an explicit POV, position and direction set the framing center when `limits`
    are not fixed. Matplotlib controls the perspective eye distance internally.
    """

    def __init__(
        self,
        axis: Axes3D | None = None,
        *,
        limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        preserve_view: bool = False,
    ) -> None:
        self._external_axis = axis
        self._limits = None if limits is None else np.asarray(limits, dtype=float)
        self._preserve_view = preserve_view
        self._has_drawn = False

    def begin(self, *, title: str, pov: Pose | None = None) -> None:
        self._saved_view = None
        if self._external_axis is None:
            figure = plt.figure(figsize=(10, 7), layout="constrained")
            self._axis = figure.add_subplot(projection="3d", proj_type="persp" if pov else "ortho")
        else:
            self._axis = self._external_axis
            if self._preserve_view and self._has_drawn:
                self._saved_view = (self._axis.elev, self._axis.azim, self._axis.roll)
            self._axis.cla()
            self._axis.set_proj_type("persp" if pov else "ortho")
        self._title = title
        self._pov = pov
        self._palette = plt.get_cmap("tab10").colors
        self._plotted = []
        self._label_colors = {}
        self._point_layers = 0

    def draw_points(self, cloud: PointCloud, *, style: PointStyle) -> None:
        if not len(cloud.xyz_m):
            return
        color = style.color
        if color is None:
            color = cloud.rgb if cloud.rgb is not None else self._palette[self._point_layers % len(self._palette)]
        self._axis.scatter(*cloud.xyz_m.T, color=color, s=style.size,
                           alpha=0.75, depthshade=False, label=cloud.label)
        self._point_layers += 1
        self._plotted.append(cloud.xyz_m)

    def draw_box(self, box: Box3D, *, style: BoxStyle) -> None:
        color = self._label_colors.setdefault(
            box.label, style.color or self._palette[len(self._label_colors) % len(self._palette)],
        )
        self._axis.add_collection3d(Line3DCollection(box.corners_m[_BOX_EDGES], colors=[color], linewidths=1.8))
        if box.name:
            top = box.corners_m.mean(axis=0)
            top[2] = box.corners_m[:, 2].max() + 0.25
            self._axis.text(*top, box.name, color=color, fontsize=8, ha="center")
        self._plotted.append(box.corners_m)

    def draw_camera(self, camera: Camera, *, style: CameraStyle) -> None:
        corners = camera.frustum_corners_m(style.frustum_distance_m)
        position = camera.pose.position_m
        color = style.color
        self._axis.scatter(*position, color=color, marker="^", s=70, depthshade=False, label=camera.label)
        arrow = camera.pose.direction * min(3.5, style.frustum_distance_m * 0.3)
        self._axis.quiver(*position, *arrow, color=color, linewidth=2, arrow_length_ratio=0.2)
        rays = np.stack((np.broadcast_to(position, corners.shape), corners), axis=1)
        self._axis.add_collection3d(Line3DCollection(rays, colors=[color], linestyles="--", alpha=0.8))
        self._axis.plot(*corners[[0, 1, 2, 3, 0]].T, color=color, linestyle=":", alpha=0.6)
        self._plotted.append(np.vstack((position, corners)))

    def finish(self) -> tuple[Figure, Axes3D]:
        axis = self._axis
        pov = self._pov
        if self._limits is not None:
            low, high = self._limits[:, 0].copy(), self._limits[:, 1].copy()
        else:
            xyz = np.concatenate(self._plotted) if self._plotted else np.array([[-1, -1, -1], [1, 1, 1]])
            low, high = xyz.min(axis=0), xyz.max(axis=0)
            pad = np.maximum((high - low) * 0.06, 0.5) if self._plotted else np.zeros(3)
            low, high = low - pad, high + pad

        elevation, azimuth, roll = 23, -63, 0
        if pov is not None:
            if self._limits is None:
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

        if self._saved_view is not None:
            elevation, azimuth, roll = self._saved_view

        axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
                 xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=self._title)
        axis.set_box_aspect(high - low)
        axis.view_init(elev=elevation, azim=azimuth, roll=roll)
        axis.grid(True)

        handles, labels = axis.get_legend_handles_labels()
        legend = dict(zip(labels, handles))
        for label, color in self._label_colors.items():
            if label and label not in legend:
                legend[label], = axis.plot([], [], [], color=color, lw=1.8)
        if legend:
            axis.legend(legend.values(), legend.keys(), loc="upper left", fontsize=8)

        self._has_drawn = True
        return axis.get_figure(), axis
