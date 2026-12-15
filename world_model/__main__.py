"""Run a synthetic scene from the command line or an editor."""

import sys
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from world_model import Box3D, Camera, PointCloud, Pose, Scene
from world_model.rendering import BoxStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend


def main() -> None:
    scene = Scene(
        boxes=(Box3D.from_center([8, 0, 1], [4, 2, 2], label="Vehicle"),),
        points=(PointCloud([[6, 0, 0], [8, 1, 0.5], [9, -1, 0.8]], label="Sensor returns"),),
        cameras=(Camera(Pose([0, 0, 1.7], [1, 0, 0]), label="Front camera"),),
        title="Synthetic sensor scene",
    )
    draw_scene(
        scene,
        MatplotlibDrawingBackend(),
        pov=Pose([10, -18, 8], [-4, 18, -6]),
        box_styles={"Vehicle": BoxStyle(color="#9141a1")},
        point_styles={"Sensor returns": PointStyle(color="#477663", size=24)},
    )
    plt.show()


if __name__ == "__main__":
    main()
