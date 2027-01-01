import unittest

import numpy as np

from world_model.sensors.frame_assembly import FrameAssembler, build_sensor_frame
from tests.sensor_fixtures import camera_image, mock_sensor_readings
from world_model.sensors.sensor_reading import SensorReading


class FrameAssemblyTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_sensor_frame_uses_only_supplied_readings(self):
        readings = {r.channel: r async for r in mock_sensor_readings(1)}
        for channels in ({"camera"}, {"camera", "radar"}, {"camera", "lidar"}, set(readings)):
            with self.subTest(channels=channels):
                frame = build_sensor_frame({name: readings[name] for name in channels})
                self.assertEqual(frame.reference_timestamp_us, readings["camera"].timestamp_us)
                self.assertEqual(set(frame.capture_timestamps_us), channels)
                self.assertEqual(set(frame.sensor_to_rig), channels)
                self.assertEqual(frame.raw_radar_points_xyz_m is None, "radar" not in channels)
                self.assertEqual(frame.raw_lidar_points_xyz_m is None, "lidar" not in channels)
                self.assertEqual(frame.radar_points_xyz_m.shape, (1 if "radar" in channels else 0, 3))
                self.assertEqual(frame.lidar_points_xyz_m.shape, (1 if "lidar" in channels else 0, 3))

    async def test_mock_assembly_and_offsets(self):
        assembler = FrameAssembler(interval_s=0)
        frames = []
        async for reading in mock_sensor_readings(1):
            frame = assembler.add_sensor_reading(reading)
            if frame is not None:
                frames.append(frame)
        frame, = frames
        np.testing.assert_allclose(frame.radar_points_xyz_m[0], [3, 0, .6])
        np.testing.assert_allclose(frame.lidar_points_xyz_m[0], [1, 0, 2.1])
        self.assertEqual(frame.capture_timestamps_us["lidar"], 8000)
        self.assertEqual(frame.calibration_version, "mock-v1")

    async def test_rate_and_skew(self):
        now = [0.0]
        assembler = FrameAssembler(clock=lambda: now[0], timeout_s=2)

        def reading(channel, timestamp):
            camera = channel == "camera"
            data = camera_image(np.zeros((1, 1, 3), np.uint8)) if camera else np.zeros((1, 3))
            return SensorReading(channel, timestamp, data, np.eye(4), "v1", np.eye(3) if camera else None)

        for channel in ("camera", "radar", "lidar"):
            frame = assembler.add_sensor_reading(reading(channel, 1))
        self.assertIsNotNone(frame)
        for channel in ("camera", "radar", "lidar"):
            frame = assembler.add_sensor_reading(reading(channel, 100))
        self.assertIsNone(frame)
        now[0] = .5
        self.assertIsNotNone(assembler.try_build_frame())
        assembler.add_sensor_reading(reading("camera", 200))
        assembler.add_sensor_reading(reading("radar", 100000))
        assembler.add_sensor_reading(reading("lidar", 100001))
        self.assertEqual(assembler.unmatched, 1)
