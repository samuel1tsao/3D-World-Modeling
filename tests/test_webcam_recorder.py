"""Round-trip webcam recordings through the existing replay path."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tests.sensor_fixtures import camera_image, mock_camera_readings
from world_model.__main__ import live_sensor_frames
from world_model.pipeline.frame_pipeline import run_capture
from world_model.adapters import load_nuscenes_dataset, read_sensor_frame
from world_model.recording.recorder import RECORDING_VERSION, completed_recordings
from world_model.recording.webcam_recorder import WebcamRecorder
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.viewer.playback import ViewerPlayback


async def webcam_frames(count):
    return [frame async for frame in assemble_sensor_frames(mock_camera_readings(count), active_channels={"camera"})]


class WebcamRecorderTests(unittest.IsolatedAsyncioTestCase):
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
            recorder = WebcamRecorder(Path(folder))
            with patch.object(Path, "glob", return_value=iter([Path("/dev/video4")])), \
                    patch("world_model.sensors.live_source.cv2.VideoCapture", return_value=camera), \
                    patch("PIL.JpegImagePlugin.JpegImageFile.load", side_effect=AssertionError("decoded JPEG")):
                await run_capture(one_frame(), recorder.write_sensor_frame)
                recorder.finish()
                dataset = load_nuscenes_dataset(recorder.output, RECORDING_VERSION)
                row, = dataset.sample_data
                self.assertEqual((row["fileformat"], row["width"], row["height"]), ("jpg", 12, 8))
                self.assertEqual((recorder.output / row["filename"]).read_bytes(), packet)
                replay = read_sensor_frame(dataset, "webcam", 0)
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
            recorder = WebcamRecorder(root)
            for frame in frames:
                recorder.write_sensor_frame(frame)
            self.assertEqual(completed_recordings(root), [])
            recorder.finish()
            self.assertEqual(completed_recordings(root), [recorder.output])

            dataset = load_nuscenes_dataset(recorder.output, RECORDING_VERSION)
            self.assertEqual(len(dataset.sample_data), 2)
            self.assertEqual([sensor["channel"] for sensor in dataset.sensor], ["CAM_FRONT"])
            playback = ViewerPlayback(dataset, dataset.scene[0]["name"], len(frames))
            self.assertEqual(playback.time_bounds_us(), (100, 500100))
            stream = playback.sensor_frames()
            try:
                for index, expected in enumerate(frames):
                    playback.request_frame(index)
                    actual = await anext(stream)
                    self.assertEqual(actual.frame_id, expected.frame_id)
                    self.assertEqual(actual.reference_timestamp_us, expected.reference_timestamp_us)
                    self.assertEqual(actual.capture_timestamps_us, expected.capture_timestamps_us)
                    self.assertEqual(actual.calibration_version, expected.calibration_version)
                    np.testing.assert_array_equal(actual.image_rgb, expected.image_rgb)
                    np.testing.assert_array_equal(actual.camera_intrinsics, expected.camera_intrinsics)
                    np.testing.assert_allclose(actual.rig_to_camera, expected.rig_to_camera, atol=1e-12)
                    self.assertEqual(actual.radar_points_xyz_m.shape, (0, 3))
                    self.assertEqual(actual.lidar_points_xyz_m.shape, (0, 3))
            finally:
                await stream.aclose()
            self.assertEqual(list(root.iterdir()), [recorder.output])

    async def test_failed_image_write_keeps_partial_run_out_of_replay(self):
        first, second = await webcam_frames(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recorder = WebcamRecorder(root)
            recorder.write_sensor_frame(first)
            with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    recorder.write_sensor_frame(second)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                recorder.finish()
            self.assertEqual(completed_recordings(root), [])
