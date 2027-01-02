"""Round-trip assembled sensor frames through the existing replay path."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tests.sensor_fixtures import camera_image, mock_camera_readings, mock_sensor_readings
from world_model.pipeline.frame_pipeline import run_capture
from world_model.adapters import load_nuscenes_dataset, read_sensor_frame
from world_model.recording.recording_library import RECORDING_VERSION, completed_recordings
from world_model.recording.recording_consumer import RecordingConsumer
from world_model.sensors.live_sensor_frame_stream import live_sensor_frames
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.recorded_scene_reader import RecordedScene


async def webcam_frames(count):
    return [frame async for frame in assemble_sensor_frames(mock_camera_readings(count), active_channels={"camera"})]


class RecordingConsumerTests(unittest.IsolatedAsyncioTestCase):
    async def test_changing_channels_and_empty_returns_keep_independent_links(self):
        frame, = [item async for item in assemble_sensor_frames(mock_sensor_readings(1))]
        empty = np.empty((0, 3))
        radar_only = replace(
            frame, frame_id="empty-radar", reference_timestamp_us=500_000,
            capture_timestamps_us={"camera": 500_000, "radar": 503_000},
            lidar_points_xyz_m=empty, raw_lidar_points_xyz_m=None,
            radar_points_xyz_m=empty, raw_radar_points_xyz_m=empty,
        )
        lidar_only = replace(
            frame, frame_id="lidar", reference_timestamp_us=1_000_000,
            capture_timestamps_us={"camera": 1_000_000, "lidar": 1_008_000},
            radar_points_xyz_m=empty, raw_radar_points_xyz_m=None, lidar_intensity=np.array([7.5]),
        )
        combined = replace(
            frame, frame_id="both", reference_timestamp_us=1_500_000,
            capture_timestamps_us={"camera": 1_500_000, "lidar": 1_508_000, "radar": 1_503_000},
            raw_lidar_points_xyz_m=None, raw_radar_points_xyz_m=None,
            radar_velocity_xyz_mps=np.array([[1., -2., 3.]]),
        )
        frames = [frame, radar_only, lidar_only, combined]

        async def source():
            for item in frames:
                yield item

        with tempfile.TemporaryDirectory() as folder:
            recorder = RecordingConsumer(Path(folder))
            await run_capture(source(), recorder)
            recorder.finish()
            dataset = load_nuscenes_dataset(recorder.output, RECORDING_VERSION)
            for index, expected in enumerate(frames):
                actual = read_sensor_frame(dataset, dataset.scene[0]["name"], index)
                self.assertEqual(actual.capture_timestamps_us, expected.capture_timestamps_us)
                self.assertEqual(actual.calibration_version, "mock-v1")
                self.assertEqual(actual.camera_image.data, expected.camera_image.data)
                for name in expected.capture_timestamps_us:
                    np.testing.assert_array_equal(actual.sensor_to_rig[name], expected.sensor_to_rig[name])
                for field in ("radar_points_xyz_m", "lidar_points_xyz_m", "lidar_intensity", "radar_velocity_xyz_mps"):
                    np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            for name, indices in (("CAM_FRONT", [0, 1, 2, 3]), ("RADAR_FRONT", [0, 1, 3]), ("LIDAR_TOP", [0, 2, 3])):
                tokens = [dataset.sample[i]["data"][name] for i in indices]
                for i, token in enumerate(tokens):
                    row = dataset.get("sample_data", token)
                    self.assertEqual(row["prev"], tokens[i - 1] if i else "")
                    self.assertEqual(row["next"], tokens[i + 1] if i + 1 < len(tokens) else "")

    async def test_bad_point_cloud_cannot_publish_a_partial_frame(self):
        frame, = [item async for item in assemble_sensor_frames(mock_sensor_readings(1))]
        with tempfile.TemporaryDirectory() as folder:
            for invalid, message in (
                (replace(frame, lidar_intensity=np.array([1, 2])), "one intensity"),
                (replace(frame, radar_velocity_xyz_mps=np.zeros((2, 3))), "one velocity"),
                (replace(frame, sensor_to_rig=None), "sensor-to-rig transform"),
            ):
                with self.subTest(message=message):
                    recorder = RecordingConsumer(Path(folder))
                    with self.assertRaisesRegex(ValueError, message):
                        recorder.write_sensor_frame(invalid)
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        recorder.finish()
            self.assertEqual(completed_recordings(Path(folder)), [])

    async def test_raw_mjpeg_reaches_disk_and_replay_without_decoding(self):
        packet = camera_image(np.full((8, 12, 3), [200, 30, 10], np.uint8), "JPEG").data + b"padding"
        camera = Mock()
        camera.read.return_value = True, np.frombuffer(packet, np.uint8).reshape(1, -1)

        async def one_frame():
            stream = live_sensor_frames()
            try:
                yield await anext(stream)
            finally:
                await stream.aclose()

        with tempfile.TemporaryDirectory() as folder:
            recorder = RecordingConsumer(Path(folder))
            with patch.object(Path, "glob", return_value=iter([Path("/dev/video4")])), \
                    patch("world_model.sensors.webcam_source.cv2.VideoCapture", return_value=camera), \
                    patch("PIL.JpegImagePlugin.JpegImageFile.load", side_effect=AssertionError("decoded JPEG")):
                await run_capture(one_frame(), recorder)
                recorder.finish()
                dataset = load_nuscenes_dataset(recorder.output, RECORDING_VERSION)
                row, = dataset.sample_data
                self.assertEqual((row["fileformat"], row["width"], row["height"]), ("jpg", 12, 8))
                self.assertEqual((recorder.output / row["filename"]).read_bytes(), packet)
                replay = read_sensor_frame(dataset, dataset.scene[0]["name"], 0)
                self.assertEqual(replay.camera_image.data, packet)
            self.assertEqual(replay.camera_image.decode_rgb().shape, (8, 12, 3))

    async def test_camera_only_recording_replays_with_exact_pixels_and_timestamps(self):
        rig_to_camera = np.array([[0, -1, 0, 1], [0, 0, -1, 2], [1, 0, 0, 3], [0, 0, 0, 1]], dtype=float)
        frames = [
            replace(frame, camera_image=camera_image(np.full((2, 3, 3), [200, 30, index], dtype=np.uint8)),
                    rig_to_camera=rig_to_camera, sensor_to_rig={"camera": np.linalg.inv(rig_to_camera)},
                    calibration_version="webcam-uncalibrated",
                    reference_timestamp_us=frame.reference_timestamp_us + 100)
            for index, frame in enumerate(await webcam_frames(2))
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recorder = RecordingConsumer(root)
            for frame in frames:
                recorder.write_sensor_frame(frame)
            self.assertEqual(completed_recordings(root), [])
            recorder.finish()
            self.assertEqual(completed_recordings(root), [recorder.output])

            dataset = load_nuscenes_dataset(recorder.output, RECORDING_VERSION)
            self.assertEqual(len(dataset.sample_data), 2)
            self.assertEqual([sensor["channel"] for sensor in dataset.sensor], ["CAM_FRONT"])
            scene = RecordedScene(dataset, dataset.scene[0]["name"])
            self.assertEqual(scene.time_bounds_us(), (100, 500100))
            for index, expected in enumerate(frames):
                actual = await scene.read_frame(index)
                self.assertEqual(actual.frame_id, expected.frame_id)
                self.assertEqual(actual.reference_timestamp_us, expected.reference_timestamp_us)
                self.assertEqual(actual.capture_timestamps_us, expected.capture_timestamps_us)
                self.assertEqual(actual.calibration_version, expected.calibration_version)
                np.testing.assert_array_equal(actual.image_rgb, expected.image_rgb)
                np.testing.assert_array_equal(actual.camera_intrinsics, expected.camera_intrinsics)
                np.testing.assert_allclose(actual.rig_to_camera, expected.rig_to_camera, atol=1e-12)
                self.assertEqual(actual.radar_points_xyz_m.shape, (0, 3))
                self.assertEqual(actual.lidar_points_xyz_m.shape, (0, 3))
            self.assertEqual(list(root.iterdir()), [recorder.output])

    async def test_failed_image_write_keeps_partial_run_out_of_replay(self):
        first, second = await webcam_frames(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recorder = RecordingConsumer(root)
            recorder.write_sensor_frame(first)
            with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    recorder.write_sensor_frame(second)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                recorder.finish()
            self.assertEqual(completed_recordings(root), [])
