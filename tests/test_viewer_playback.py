import asyncio
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from world_model import PointCloud, Scene
from world_model.__main__ import main
from world_model.models import BEVFormer
from world_model.sensors.frame_assembly import assemble_sensor_frames
from tests.sensor_fixtures import mock_sensor_readings
from world_model.viewer import SceneViewer, ViewerPlayback
from world_model.world.occupancy import rasterize


class ViewerPlaybackTests(unittest.TestCase):
    def test_viewer_only_requests_a_frame(self):
        playback = ViewerPlayback(None, "test", 3)
        with patch("world_model.__main__.run_capture") as capture:
            viewer = SceneViewer(playback, 3, start_frame=1)
            self.addCleanup(plt.close, viewer.fig)
            self.addCleanup(viewer.on_close, None)
            _, scene, index, _, _ = playback.requests.get_nowait()
            self.assertEqual((scene, index), ("test", 1))
            capture.assert_not_called()

    def test_grid_and_radar_align_and_clear_on_missing_occupancy(self):
        playback = ViewerPlayback(None, "test", 2)
        playback.frame_indices = {"a": 0, "b": 1}
        viewer = SceneViewer(playback, 2)
        self.addCleanup(plt.close, viewer.fig)
        self.addCleanup(viewer.on_close, None)
        radar = PointCloud([[2.5, 1.5, 0]], label="Custom radar label", sensor="radar")
        scene = Scene(points=(radar,))
        predictions = Scene(points=(PointCloud([[2.5, 1.5, 0]]),))
        grid = rasterize(predictions, 4, 1)
        playback.receive_scene(replace(scene, frame_id="a", occupancy_grid=grid))
        viewer.display_completed_scenes()
        axis = viewer.grid_ax
        np.testing.assert_allclose(axis.collections[0].get_offsets(), [[-1.5, 2.5]])
        np.testing.assert_array_equal(np.argwhere(axis.images[0].get_array()), [[6, 2]])
        viewer.render_frame(1)
        playback.receive_scene(replace(scene, frame_id="b"))
        viewer.display_completed_scenes()
        self.assertEqual(len(axis.images), 0)
        self.assertEqual(viewer.displayed_frame, 1)

    def test_repeated_seek_can_deliver_the_same_sample_twice(self):
        playback = ViewerPlayback(None, "test", 3)
        playback.frame_indices["sample-1"] = 1
        for _ in range(2):
            playback.receive_scene(Scene(frame_id="sample-1", title="display only"))
            index, _, error = playback.results.get_nowait()
            self.assertEqual(index, 1)
            self.assertIsNone(error)

    def test_main_runs_recording_and_inference_during_play_and_seek(self):
        async def make_frame():
            return [frame async for frame in assemble_sensor_frames(mock_sensor_readings(1))][0]

        frame = asyncio.run(make_frame())

        def load_frame(dataset, scene, index):
            return replace(frame, frame_id=f"sample-{index}")

        def wait_for_frame(viewer, index):
            deadline = time.monotonic() + 5
            while viewer.displayed_frame != index and time.monotonic() < deadline:
                viewer.display_completed_scenes()
                time.sleep(.01)
            self.assertEqual(viewer.displayed_frame, index)

        predicted = []

        def predict(frame):
            predicted.append(frame.frame_id)
            return []

        def interact_with_viewer(*, block):
            viewer = plt.gcf()._viewer
            self.addCleanup(plt.close, viewer.fig)
            wait_for_frame(viewer, 0)
            viewer.toggle_play()
            viewer.on_timer()
            wait_for_frame(viewer, 1)
            viewer.render_frame(0)
            wait_for_frame(viewer, 0)
            viewer.on_close(None)

        with (
            patch("world_model.__main__.load_nuscenes_dataset"),
            patch("world_model.__main__.scene_frame_count", return_value=3),
            patch("world_model.viewer.playback.read_sensor_frame", side_effect=load_frame),
            patch.object(plt, "show", side_effect=interact_with_viewer),
            self.assertLogs("world_model.recording.frame_log", level="INFO") as logs,
        ):
            with patch("world_model.config.STARTUP", "matplotlib"):
                main(model=BEVFormer(predict))

        self.assertEqual(predicted, ["sample-0", "sample-1", "sample-0"])
        self.assertIn("sample-0", "\n".join(logs.output))
        self.assertIn("sample-1", "\n".join(logs.output))
