"""Bird's-eye view with forward up and vehicle left on screen left."""
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from world_model import Scene


def draw_occupancy(axis: Axes, scene: Scene, span: float) -> None:
    axis.clear()
    grid = scene.occupancy_grid
    unknown, occupied = "#243244", "#ff7969"
    axis.set_facecolor(unknown)
    handles = []
    if grid is not None:
        radius = grid.range_m
        span = min(span, radius)
        axis.imshow(grid.occupied[:, ::-1], origin="lower", interpolation="nearest",
                    extent=(-radius, radius, -radius, radius), cmap=ListedColormap([unknown, occupied]),
                    vmin=0, vmax=1)
        handles.extend([Patch(color=occupied, label="Occupied"), Patch(color=unknown, label="Unknown")])
    for cloud in scene.points:
        if cloud.sensor == "radar":
            x, y = cloud.xyz_m[:, :2].T
            radar = axis.scatter(-y, x, s=24, c="#46e9ff", edgecolors="#0b4556", linewidths=.6, label="Radar")
            handles.append(radar)
    ego = axis.scatter(0, 0, marker="^", c="white", edgecolors="#122030", s=80, label="Ego", zorder=3)
    title = "Occupancy and radar" if grid is not None else "Radar (occupancy unavailable)"
    axis.set(title=title, xlabel="Right (m)", ylabel="Forward (m)",
             xlim=(-span, span), ylim=(-span, span), aspect="equal")
    axis.grid(color="white", alpha=.13)
    axis.legend(handles=[*handles, ego], loc="upper center", bbox_to_anchor=(.5, -.13),
                ncol=len(handles) + 1, fontsize=8, frameon=False)
