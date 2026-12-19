import asyncio
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from world_model.__main__ import create_nuscenes_viewer
from world_model.sensor_stream import mock_sensor_readings
from world_model.sensors.frame_assembly import assemble_sensor_frames


class ViewerPlaybackTests(unittest.TestCase):
    def test_play_and_seek_use_shared_recorder(self):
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

        with patch("world_model.__main__.scene_frame_count", return_value=3), \
             patch("world_model.viewer_playback.read_sensor_frame", side_effect=load_frame), \
             self.assertLogs("world_model.sensors.frame_log", level="INFO") as logs:
            fig, _ = create_nuscenes_viewer(None, "test", include_annotations=False)
            viewer = fig._viewer
            try:
                wait_for_frame(viewer, 0)
                viewer.toggle_play()
                viewer.on_timer()
                wait_for_frame(viewer, 1)
                viewer.render_frame(0)
                wait_for_frame(viewer, 0)
            finally:
                viewer.on_close(None)
                viewer.playback.thread.join(5)
                plt.close(fig)
        self.assertIn("sample-0", "\n".join(logs.output))
        self.assertIn("sample-1", "\n".join(logs.output))
