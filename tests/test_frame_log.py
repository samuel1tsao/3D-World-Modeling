import unittest

from world_model.sensor_stream import mock_sensor_readings
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.recording import NuScenesRecorder


class FrameLogTests(unittest.IsolatedAsyncioTestCase):
    async def test_summary_identifies_frame_and_sensor_arrays(self):
        frames = assemble_sensor_frames(mock_sensor_readings(1))
        try:
            frame = await anext(frames)
            with self.assertLogs("world_model.sensors.frame_log", level="INFO") as logs:
                recorder = NuScenesRecorder()
                recorder.write_sensor_frame(frame)
                recorder.finish()
            message = "\n".join(logs.output)
            self.assertIn(frame.frame_id, message)
            self.assertIn("Camera RGB: shape=(48, 64, 3)", message)
            self.assertIn("Radar XYZ:", message)
            self.assertIn("LiDAR XYZ:", message)
            self.assertIn("mock-v1", message)
        finally:
            await frames.aclose()
