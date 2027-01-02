import asyncio
import threading
import unittest
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from world_model.pipeline.frame_pipeline import run_capture
from world_model.adapters import SensorFrame
from world_model.world.world_builder import WorldBuilder
from world_model.sensors.live_sensor_frame_stream import live_sensor_frames
from world_model.sensors.frame_assembly import FrameAssembler, assemble_sensor_frames
from tests.sensor_fixtures import RecordingProbe, camera_image, mock_sensor_readings
from world_model.sensors.sensor_reading import SensorReading


def reading(channel, timestamp=1, version="v1"):
    camera = channel == "camera"
    data = camera_image(np.zeros((2, 2, 3), dtype=np.uint8)) if camera else np.ones((1, 3))
    return SensorReading(channel, timestamp, data, np.eye(4), version, np.eye(3) if camera else None)


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_startup_keeps_first_image_and_reuses_camera(self):
        camera = Mock()
        packets = [camera_image(np.full((2, 3, 3), i, np.uint8), "JPEG").data + b"padding" for i in (3, 40)]
        buffer = np.frombuffer(packets[0], np.uint8).copy()
        camera.read.side_effect = [(True, buffer.reshape(1, -1)), (True, np.frombuffer(packets[1], np.uint8))]
        with patch.object(Path, "glob", return_value=iter([Path("/dev/video4")])), \
                patch("world_model.sensors.webcam_source.cv2.VideoCapture", return_value=camera) as opened, \
                patch("world_model.sensors.live_sensor_frame_stream.assemble_sensor_frames", wraps=assemble_sensor_frames) as assemble:
            async with aclosing(live_sensor_frames()) as stream:
                frames = [await anext(stream), await anext(stream)]
        self.assertEqual(assemble.call_args.kwargs["active_channels"], {"camera"})
        opened.assert_called_once()
        camera.open.assert_called_once()
        camera.release.assert_called_once()
        camera.set.assert_any_call(cv2.CAP_PROP_CONVERT_RGB, 0)
        buffer[:] = 0
        self.assertEqual([frame.camera_image.data for frame in frames], packets)
        np.testing.assert_equal(frames[0].camera_intrinsics, [[3, 0, 1.5], [0, 3, 1], [0, 0, 1]])
        self.assertTrue(all(set(f.capture_timestamps_us) == {"camera"} for f in frames))

    async def test_live_startup_requires_a_usable_camera(self):
        with patch.object(Path, "glob", return_value=iter([])), self.assertRaisesRegex(OSError, "not found"):
            await anext(live_sensor_frames())
        camera = Mock()
        camera.read.return_value = False, None
        with patch.object(Path, "glob", return_value=iter([Path("/dev/video4")])), \
                patch("world_model.sensors.webcam_source.cv2.VideoCapture", return_value=camera), \
                self.assertRaisesRegex(OSError, "No image"):
            await anext(live_sensor_frames())
        camera.release.assert_called_once()

    async def test_live_capture_rejects_decoded_or_incomplete_packets(self):
        jpeg = camera_image(np.zeros((2, 3, 3), np.uint8), "JPEG").data
        for packet in (np.zeros((2, 3, 3), np.uint8), np.frombuffer(jpeg[:-2], np.uint8)):
            camera = Mock()
            camera.read.return_value = True, packet
            with self.subTest(shape=packet.shape), \
                    patch.object(Path, "glob", return_value=iter([Path("/dev/video4")])), \
                    patch("world_model.sensors.webcam_source.cv2.VideoCapture", return_value=camera), \
                    self.assertRaisesRegex(OSError, "JPEG"):
                await anext(live_sensor_frames())
            camera.release.assert_called_once()

    async def test_stopping_live_capture_releases_the_camera(self):
        camera = Mock()
        packet = camera_image(np.zeros((2, 2, 3), np.uint8), "JPEG").data
        camera.read.return_value = True, np.frombuffer(packet, np.uint8)
        with patch.object(Path, "glob", return_value=iter([Path("/dev/video4")])), \
                patch("world_model.sensors.webcam_source.cv2.VideoCapture", return_value=camera):
            frames = live_sensor_frames()
            frame = await anext(frames)
            self.assertEqual(set(frame.capture_timestamps_us), {"camera"})
            camera.release.assert_not_called()
            await frames.aclose()
            camera.release.assert_called_once()

    def test_waits_for_latest_reading_from_each_active_sensor(self):
        for active, inactive in (("lidar", "radar"), ("radar", "lidar")):
            with self.subTest(active=active):
                assembler = FrameAssembler(interval_s=0, active_channels={"camera", active})
                self.assertIsNone(assembler.add_sensor_reading(reading("camera", 1)))
                self.assertIsNone(assembler.add_sensor_reading(reading(inactive, 2)))
                self.assertIsNone(assembler.add_sensor_reading(reading("camera", 3)))
                frame = assembler.add_sensor_reading(reading(active, 4))
                self.assertEqual(frame.capture_timestamps_us, {"camera": 3, active: 4})
                self.assertIsNone(assembler.add_sensor_reading(reading("camera", 5)))

    def test_rejects_missing_camera_and_unknown_channels(self):
        for channels in ({"lidar"}, {"camera", "unknown"}):
            with self.subTest(channels=channels), self.assertRaises(ValueError):
                FrameAssembler(active_channels=channels)

    async def test_mock_capture(self):
        recorded, scenes = [], []
        await run_capture(assemble_sensor_frames(mock_sensor_readings(1)), RecordingProbe(recorded.append), scenes.append)
        frame, = recorded
        self.assertIsInstance(frame, SensorFrame)
        self.assertEqual(scenes[0].frame_id, frame.frame_id)
        self.assertEqual(frame.capture_timestamps_us["lidar"], 8000)
        np.testing.assert_allclose(scenes[0].points[0].xyz_m, [[1, 0, 2.1]])
        np.testing.assert_allclose(scenes[0].points[1].xyz_m, [[3, 0, .6]])
        np.testing.assert_allclose(frame.rig_to_camera[:3, 3], [-1.5, 0, -1.8])

    async def test_reader_owns_reused_buffers(self):
        async def source():
            camera = reading("camera")
            yield camera
            camera.camera_intrinsics[:] = 99
            radar = reading("radar")
            yield radar
            radar.data[:] = 99
            yield reading("lidar")

        frame, = [item async for item in assemble_sensor_frames(source())]
        np.testing.assert_equal(frame.camera_intrinsics, np.eye(3))
        np.testing.assert_equal(frame.radar_points_xyz_m, [[1, 1, 1]])

    async def test_rejected_readings_allow_retries_at_the_same_timestamp(self):
        async def source():
            yield replace(reading("camera"), camera_intrinsics=None)
            yield replace(reading("radar"), data=None)
            yield replace(reading("lidar"), sensor_to_rig=None)
            yield reading("camera")
            yield reading("radar")
            yield reading("lidar")

        errors = []
        frames = assemble_sensor_frames(source(), report=lambda item, code: errors.append(code))
        frame, = [item async for item in frames]
        self.assertEqual(errors, ["invalid_camera", "invalid_points", "invalid_transform"])
        self.assertEqual(frame.capture_timestamps_us, {"camera": 1, "radar": 1, "lidar": 1})

    async def test_invalid_or_incomplete_readings_stay_off_bus(self):
        async def source():
            yield replace(reading("radar"), data=np.zeros((2, 2)))
            yield replace(reading("camera"), sensor_to_rig=np.zeros((4, 4)))
            yield reading("camera")
            yield reading("camera")
            yield reading("camera", 2)
            yield reading("radar", 20)
            yield reading("lidar", 21)
            yield reading("camera", 22, "v2")

        errors = []
        frames = assemble_sensor_frames(source(), max_skew_us=5, report=lambda item, code: errors.append(code))
        self.assertEqual([frame async for frame in frames], [])
        self.assertEqual(set(errors), {"invalid_points", "invalid_transform", "out_of_order",
                                       "replaced", "skew", "calibration_mismatch", "shutdown_incomplete"})

    async def test_idle_timeout_and_cancellation(self):
        timeout = asyncio.Event()

        async def source():
            yield reading("camera")
            await asyncio.Event().wait()

        def report(item, code):
            if code == "timeout":
                timeout.set()

        frames = assemble_sensor_frames(source(), timeout_s=.02, report=report)
        task = asyncio.create_task(run_capture(frames, RecordingProbe(self.fail), self.fail))
        await asyncio.wait_for(timeout.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_stalled_world_does_not_delay_recording(self):
        first = await anext(assemble_sensor_frames(mock_sensor_readings(1)))
        building, recorded_all = threading.Event(), threading.Event()
        recorded, scenes = [], []

        async def source():
            yield first
            self.assertTrue(await asyncio.to_thread(building.wait, 2))
            yield replace(first, frame_id="second")
            yield replace(first, frame_id="third")

        def record(frame):
            recorded.append(frame.frame_id)
            if len(recorded) == 3:
                recorded_all.set()

        class SlowBuilder(WorldBuilder):
            def build(builder, frame, predictions):
                building.set()
                self.assertTrue(recorded_all.wait(2))
                return super().build(frame, predictions)

        skipped = await run_capture(source(), RecordingProbe(record), scenes.append, builder=SlowBuilder())
        self.assertEqual(skipped, 1)
        self.assertEqual(recorded, [first.frame_id, "second", "third"])
        self.assertEqual([world.frame_id for world in scenes], [first.frame_id, "third"])

    async def test_stalled_recorder_does_not_delay_inference(self):
        first = await anext(assemble_sensor_frames(mock_sensor_readings(1)))
        second = replace(first, frame_id="second")
        writing, predicted_second = threading.Event(), threading.Event()
        recorded = []

        async def source():
            yield first
            self.assertTrue(await asyncio.to_thread(writing.wait, 2))
            yield second

        def slow_write(frame):
            if frame is first:
                writing.set()
                self.assertTrue(predicted_second.wait(2))
            recorded.append(frame.frame_id)

        def predict(frame):
            if frame.frame_id == second.frame_id:
                predicted_second.set()

        await run_capture(source(), RecordingProbe(slow_write), model=Mock(predict=predict))
        self.assertEqual(recorded, [first.frame_id, second.frame_id])

    async def test_source_error_drains_frames(self):
        async def source():
            yield await anext(assemble_sensor_frames(mock_sensor_readings(1)))
            raise OSError("disconnected")

        recorded, scenes = [], []
        with self.assertRaisesRegex(OSError, "disconnected"):
            await run_capture(source(), RecordingProbe(recorded.append), scenes.append)
        self.assertEqual(recorded[0].frame_id, scenes[0].frame_id)

    async def test_failed_writer_stops_idle_source(self):
        async def source():
            yield await anext(assemble_sensor_frames(mock_sensor_readings(1)))
            await asyncio.Event().wait()

        def fail_write(frame):
            raise OSError("disk full")

        with self.assertRaises(ExceptionGroup) as raised:
            await asyncio.wait_for(run_capture(source(), RecordingProbe(fail_write), lambda scene: None), 2)
        self.assertIsInstance(raised.exception.exceptions[0], OSError)

    async def test_recorder_overflow_drains_accepted_frames_and_fails(self):
        first = await anext(assemble_sensor_frames(mock_sensor_readings(1)))
        writing, release = threading.Event(), threading.Event()
        recorded = []

        def slow_write(frame):
            writing.set()
            self.assertTrue(release.wait(2))
            recorded.append(frame.frame_id)

        async def source():
            try:
                yield first
                self.assertTrue(await asyncio.to_thread(writing.wait, 2))
                yield replace(first, frame_id="queued")
                yield replace(first, frame_id="overflow")
                self.fail("Capture continued after the recording queue filled")
            finally:
                release.set()

        with self.assertRaises(ExceptionGroup) as raised:
            await run_capture(source(), RecordingProbe(slow_write), lambda scene: None, recorder_capacity=1)
        self.assertIsInstance(raised.exception.exceptions[0], BufferError)
        self.assertEqual(recorded, [first.frame_id, "queued"])
