"""Matplotlib controls for viewing a sequence of 3D scenes."""
import queue

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from world_model import Pose
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.occupancy import draw_occupancy
from world_model.rendering.matplotlib import MatplotlibDrawingBackend


NUSCENES_BOX_STYLES = {
    "vehicle.car": BoxStyle(color="#9141a1"),
    "vehicle.truck": BoxStyle(color="#6a3d9a"),
    "vehicle.bus.rigid": BoxStyle(color="#386cb0"),
    "vehicle.bus.bendy": BoxStyle(color="#386cb0"),
    "vehicle.construction": BoxStyle(color="#b15928"),
    "vehicle.trailer": BoxStyle(color="#5e4fa2"),
    "vehicle.bicycle": BoxStyle(color="#1b9e77"),
    "vehicle.motorcycle": BoxStyle(color="#1b9e77"),
    "human.pedestrian.adult": BoxStyle(color="#d95f02"),
    "human.pedestrian.child": BoxStyle(color="#e7298a"),
    "human.pedestrian.construction_worker": BoxStyle(color="#e6ab02"),
    "movable_object.barrier": BoxStyle(color="#7570b3"),
    "movable_object.trafficcone": BoxStyle(color="#e66101"),
    "movable_object.pushable_pullable": BoxStyle(color="#666666"),
}
NUSCENES_POINT_STYLES = {
    "LiDAR returns": PointStyle(color="#477663", size=3.0),
    "Occupied points": PointStyle(color="#ff7969", size=18.0),
    "Radar detections": PointStyle(color="#be3048", size=24.0),
}
NUSCENES_CAMERA_STYLES = {
    "Front camera": CameraStyle(color="#176b93", frustum_distance_m=20.0),
}


class SceneViewer:
    """Display scenes supplied by a callback and provide playback controls."""

    def __init__(self, playback, total_frames, start_frame=0, max_range_m=45.0, fps=2.0):
        if not 0 <= start_frame < total_frames:
            raise IndexError(f"Frame {start_frame} is outside 0..{total_frames - 1}")
        self.playback = playback
        self.total_frames = total_frames
        self.frame = start_frame
        self.playing = False
        self.displayed_frame = None
        self.updating_slider = False
        span = max_range_m if max_range_m is not None else 60.0
        self.pov = Pose([-span * 0.7, -span * 0.35, span * 0.45], [span * 0.7, span * 0.35, -span * 0.35])
        self.span = span
        self.fig = plt.figure(figsize=(14, 8))
        self.grid_ax = self.fig.add_axes([.615, .24, .36, .63])
        self.ax = self.fig.add_axes([0.01, 0.13, 0.55, 0.77], projection="3d", proj_type="persp")
        self.backend = MatplotlibDrawingBackend(axis=self.ax, limits=((-span, span), (-span, span), (-2.0, 12.0)), preserve_view=True)
        slider_ax = self.fig.add_axes([0.14, 0.065, 0.72, 0.03])
        self.slider = Slider(slider_ax, "Frame", 0, total_frames - 1, valinit=start_frame, valstep=1, valfmt="%0.0f")
        self.prev_btn = Button(self.fig.add_axes([0.33, 0.015, 0.10, 0.038]), "< Prev")
        self.play_btn = Button(self.fig.add_axes([0.45, 0.015, 0.12, 0.038]), "Play")
        self.next_btn = Button(self.fig.add_axes([0.59, 0.015, 0.10, 0.038]), "Next >")
        self.timer = self.fig.canvas.new_timer(interval=max(50, int(1000 / max(fps, 0.1))))
        self.timer.add_callback(self.on_timer)
        self.scene_timer = self.fig.canvas.new_timer(interval=50)
        self.scene_timer.add_callback(self.display_completed_scenes)
        self.scene_timer.start()
        self.slider.on_changed(self.on_slider)
        self.prev_btn.on_clicked(lambda event: self.render_frame(self.frame - 1))
        self.next_btn.on_clicked(lambda event: self.render_frame(self.frame + 1))
        self.play_btn.on_clicked(self.toggle_play)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.fig.text(0.5, 0.965, "Left / Right: step frame   |   Space: play / pause   |   Drag: orbit 3D view", ha="center", fontsize=8.5, color="#555555")
        # Keep the callbacks and widgets alive while the figure is open.
        self.fig._viewer = self
        self.render_frame(start_frame)

    def render_frame(self, index):
        self.frame = int(index) % self.total_frames
        self.playback.request_frame(self.frame)
        if int(self.slider.val) != self.frame:
            self.updating_slider = True
            try:
                self.slider.set_val(self.frame)
            finally:
                self.updating_slider = False
        self.fig.canvas.draw_idle()

    def display_completed_scenes(self):
        while True:
            try:
                index, scene, error = self.playback.results.get_nowait()
            except queue.Empty:
                return
            if error:
                self.playing = False
                self.timer.stop()
                self.play_btn.label.set_text("Play")
                self.fig.suptitle(f"Playback failed: {error}")
                self.fig.canvas.draw_idle()
            elif index == self.frame:
                draw_occupancy(self.grid_ax, scene, self.span)
                draw_scene(scene, self.backend, pov=self.pov, box_styles=NUSCENES_BOX_STYLES,
                           point_styles=NUSCENES_POINT_STYLES, camera_styles=NUSCENES_CAMERA_STYLES)
                self.displayed_frame = index
                self.fig.canvas.draw_idle()

    def on_timer(self):
        if self.playing and self.displayed_frame == self.frame:
            self.render_frame(self.frame + 1)

    def on_close(self, event):
        self.timer.stop()
        self.scene_timer.stop()
        self.playback.close()

    def toggle_play(self, event=None):
        self.playing = not self.playing
        self.play_btn.label.set_text("Pause" if self.playing else "Play")
        if self.playing:
            self.timer.start()
        else:
            self.timer.stop()
        self.fig.canvas.draw_idle()

    def on_slider(self, value):
        if not self.updating_slider:
            self.render_frame(int(value))

    def on_key(self, event):
        if event.key in ("right", "d"):
            self.render_frame(self.frame + 1)
        elif event.key in ("left", "a"):
            self.render_frame(self.frame - 1)
        elif event.key == " ":
            self.toggle_play()
