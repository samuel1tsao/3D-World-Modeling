import unittest

from world_model.recording.frame_log import log_sensor_frame
from world_model.sensors.frame_assembly import assemble_sensor_frames
from tests.sensor_fixtures import mock_sensor_readings


class FrameLogTests(unittest.IsolatedAsyncioTestCase):
    async def test_summary_identifies_frame_and_sensor_arrays(self):
        frames = assemble_sensor_frames(mock_sensor_readings(1))
        try:
            frame = await anext(frames)
            with self.assertLogs("world_model.recording.frame_log", level="INFO") as logs:
                log_sensor_frame(frame)
            message = "\n".join(logs.output)
            self.assertIn(frame.frame_id, message)
            self.assertIn("Camera: png 64x48", message)
            self.assertIn("Radar XYZ:", message)
            self.assertIn("LiDAR XYZ:", message)
            self.assertIn("mock-v1", message)
        finally:
            await frames.aclose()
