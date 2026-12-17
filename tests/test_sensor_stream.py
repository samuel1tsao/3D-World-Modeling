import unittest
import warnings

import numpy as np

from world_model.sensor_stream import FrameQueue, FrameWorker, SensorReading, mock_sensor_readings, run_worker


class SensorStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock_assembly_and_offsets(self):
        queue = FrameQueue()
        worker = FrameWorker(queue, interval_s=0)
        await run_worker(worker, mock_sensor_readings(1))
        frame = await queue.get()
        np.testing.assert_allclose(frame.radar_points_xyz_m[0], [3, 0, .6])
        np.testing.assert_allclose(frame.lidar_points_xyz_m[0], [1, 0, 2.1])
        self.assertEqual(frame.capture_timestamps_us["lidar"], 8000)
        self.assertEqual(frame.calibration_version, "mock-v1")

    async def test_fifo_eviction_and_warning(self):
        queue = FrameQueue(capacity=2, warning_bytes=1)
        worker = FrameWorker(queue, interval_s=0)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            await run_worker(worker, mock_sensor_readings(3))
        self.assertTrue(seen)
        self.assertEqual(queue.evicted, 1)
        self.assertEqual((await queue.get()).reference_timestamp_us, 500000)
        self.assertEqual((await queue.get()).reference_timestamp_us, 1000000)

    async def test_rate_and_skew(self):
        now = [0.0]
        queue = FrameQueue()
        worker = FrameWorker(queue, clock=lambda: now[0], timeout_s=2)
        def reading(channel, timestamp):
            return SensorReading(channel, timestamp, np.zeros((1, 3)), np.eye(4), "v1", np.eye(3) if channel == "camera" else None)
        for channel in ("camera", "radar", "lidar"):
            worker.add(reading(channel, 1))
        for channel in ("camera", "radar", "lidar"):
            worker.add(reading(channel, 100))
        self.assertEqual(queue.depth, 1)
        now[0] = .5
        worker.flush()
        self.assertEqual(queue.depth, 2)
        worker.add(reading("camera", 200))
        worker.add(reading("radar", 100000))
        worker.add(reading("lidar", 100001))
        self.assertEqual(worker.unmatched, 1)
