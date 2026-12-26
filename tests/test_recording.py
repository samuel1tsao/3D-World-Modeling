"""Round-trip the local mini dataset when available."""
import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.sensor_fixtures import mock_camera_readings

from world_model.adapters import load_nuscenes_dataset, read_sensor_frame, scene_frame_count
from world_model import __main__ as app
from world_model.__main__ import run_capture
from world_model.recording.recorder import (
    RECORDING_VERSION, NuScenesRecorder, create_recording_directory, latest_recording,
)
from world_model.sensors.nuscenes_source import read_nuscenes_frames
from world_model.viewer.playback import ViewerPlayback


ROOT = Path(__file__).resolve().parents[1] / "data" / "nuscenes"


class RecordingFolderTests(unittest.TestCase):
    def test_live_recording_command_publishes_two_camera_only_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs = []
            for count in (2, 1):
                with patch("world_model.sensors.live_source.read_camera", lambda: mock_camera_readings(count)):
                    app.main(["--capture", "live", "--record", "--count", str(count),
                              "--model", "none", "--recordings-root", folder])
                runs.append(latest_recording(root))

            self.assertNotEqual(*runs)
            for args, expected, count in (
                (["--replay", "--recordings-root", folder], runs[1], 1),
                (["--replay", str(runs[0])], runs[0], 2),
            ):
                options = app.parse_args(args)
                dataset = app.open_dataset(options)
                self.assertEqual(Path(dataset.dataroot), expected.resolve())
                self.assertEqual(scene_frame_count(dataset, options.scene), count)
                frame = read_sensor_frame(dataset, options.scene, count - 1)
                self.assertEqual(set(frame.capture_timestamps_us), {"camera"})
                self.assertEqual(frame.radar_points_xyz_m.shape, (0, 3))
                self.assertEqual(frame.lidar_points_xyz_m.shape, (0, 3))
            self.assertEqual(set(root.iterdir()), set(runs))

    def test_live_recording_requires_bounded_terminal_capture(self):
        for options in ([], ["--web", "--count", "1"]):
            with self.assertRaisesRegex(SystemExit, "finite --count"):
                app.main(["--capture", "live", "--record", *options])

    def test_live_capture_does_not_create_a_recording(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(app, "RECORDING_ROOT", Path(folder)):
            with patch("world_model.sensors.live_source.read_camera", mock_camera_readings):
                app.main(["--capture", "live", "--count", "1", "--model", "none"])
            self.assertEqual(list(Path(folder).iterdir()), [])
            output = Path(folder) / "live"
            with self.assertRaises(SystemExit):
                app.main(["--capture", "live", "--record-to", str(output), "--model", "none"])
            self.assertFalse(output.exists())

    def test_same_second_captures_and_unfinished_runs(self):
        with tempfile.TemporaryDirectory() as folder, patch("world_model.recording.recorder.datetime") as clock:
            root = Path(folder) / "recorder"
            clock.now.return_value.strftime.return_value = "2026_12_20_090405"
            with self.assertRaises(FileNotFoundError):
                latest_recording(root)
            for index in range(11):
                output = create_recording_directory(root)
                (output / RECORDING_VERSION).mkdir()
                (output / RECORDING_VERSION / "scene.json").write_text("[]")
            self.assertEqual(output.name, "2026_12_20_090405_10")
            create_recording_directory(root)
            self.assertEqual(latest_recording(root), output)


@unittest.skipUnless((ROOT / "v1.0-mini" / "sample.json").is_file(), "nuScenes mini unavailable")
class RecordingTests(unittest.TestCase):
    def test_replay_accepts_camera_only_sample(self):
        source = load_nuscenes_dataset(ROOT)
        scene = "scene-0061"
        expected = read_sensor_frame(source, scene, 0)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "recording"
            recorder = NuScenesRecorder(output, source_dataset=source, source_scene=scene)
            recorder.write_sensor_frame(expected)
            recorder.finish()

            # Derive a camera-only fixture from the exported sample and camera file.
            table = output / RECORDING_VERSION / "sample_data.json"
            args = app.parse_args(["--replay", str(output)])
            dataset = app.open_dataset(args)
            camera_token = dataset.get("sample", expected.frame_id)["data"]["CAM_FRONT"]
            captures = json.loads(table.read_text(encoding="utf-8"))
            for capture in captures:
                if capture["token"] != camera_token:
                    (output / capture["filename"]).unlink()
            with self.assertRaises(FileNotFoundError):
                read_sensor_frame(dataset, scene, 0)
            table.write_text(json.dumps([capture for capture in captures if capture["token"] == camera_token]),
                             encoding="utf-8")

            playback = ViewerPlayback(app.open_dataset(args), scene, 1)

            async def load_frame():
                playback.request_frame(0)
                frames = playback.sensor_frames()
                try:
                    return await anext(frames)
                finally:
                    await frames.aclose()

            actual = asyncio.run(load_frame())
            self.assertEqual(actual.frame_id, expected.frame_id)
            self.assertEqual(actual.reference_timestamp_us, expected.reference_timestamp_us)
            self.assertEqual(actual.capture_timestamps_us, {"camera": expected.capture_timestamps_us["camera"]})
            self.assertEqual(set(actual.sensor_to_rig), {"camera"})
            for field in ("image_rgb", "camera_intrinsics", "rig_to_camera"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            self.assertEqual(actual.radar_points_xyz_m.shape, (0, 3))
            self.assertEqual(actual.lidar_points_xyz_m.shape, (0, 3))
            self.assertIsNone(actual.radar_velocity_xyz_mps)
            self.assertIsNone(actual.lidar_intensity)

    def test_ide_capture_twice_and_replay_latest(self):
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
            app, DEFAULT_MODE="nuscenes", DEFAULT_COUNT=2, RECORDING_ROOT=Path(folder),
            DEFAULT_REPLAY_FROM=Path(folder), DEFAULT_RECORD_TO=None,
        ):
            app.main([])
            first = latest_recording(Path(folder))
            app.main([])
            second = latest_recording(Path(folder))
            self.assertNotEqual(first, second)
            with patch.object(app, "DEFAULT_MODE", "replay"), patch("world_model.viewer.matplotlib_viewer.SceneViewer") as viewer, \
                    patch.object(app.plt, "show"):
                app.main([])
                playback, count = viewer.call_args.args
                self.assertEqual(Path(playback.dataset.dataroot), second.resolve())
                self.assertEqual(count, 2)
                self.assertIsNone(read_sensor_frame(playback.dataset, playback.scene, 0).annotations)
            self.assertEqual(set(Path(folder).iterdir()), {first, second})

    def test_capture_and_replay_commands(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(app, "RECORDING_ROOT", Path(folder)):
            app.main(["--capture", "nuscenes", "--scene", "scene-0103", "--count", "2"])
            output = latest_recording(Path(folder))
            self.assertRegex(output.name, r"^\d{4}_\d{2}_\d{2}_\d{6}$")
            with patch("world_model.viewer.matplotlib_viewer.SceneViewer") as viewer, patch.object(app.plt, "show"):
                for command in (["--replay"], ["--replay", folder], ["--replay", str(output)]):
                    app.main(command)
                    playback, count = viewer.call_args.args
                    self.assertEqual((playback.scene, count), ("scene-0103", 2))
                    self.assertEqual(Path(playback.dataset.dataroot), output.resolve())
            self.assertEqual(list(Path(folder).iterdir()), [output])

    def test_recording_reopens_without_original_files(self):
        source = load_nuscenes_dataset(ROOT)
        scene = "scene-0061"
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "recording"
            recorder = NuScenesRecorder(output, source_dataset=source, source_scene=scene)
            scenes = []
            frames = read_nuscenes_frames(source, scene, count=3)
            asyncio.run(run_capture(frames, recorder.write_sensor_frame, scenes.append))
            recorder.finish()

            replay = load_nuscenes_dataset(output, "v1.0-test")
            self.assertEqual(scene_frame_count(replay, scene), 3)
            for index in range(3):
                expected = read_sensor_frame(source, scene, index)
                actual = read_sensor_frame(replay, scene, index)
                self.assertEqual(actual.frame_id, expected.frame_id)
                self.assertIsNone(actual.annotations)
                self.assertEqual(actual.capture_timestamps_us, expected.capture_timestamps_us)
                for field in ("image_rgb", "camera_intrinsics", "rig_to_camera", "lidar_points_xyz_m",
                              "lidar_intensity", "radar_points_xyz_m", "radar_velocity_xyz_mps"):
                    np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            self.assertEqual(scenes[-1].frame_id, actual.frame_id)
            self.assertEqual(replay.get("sample", actual.frame_id)["next"], "")
            checks = (output / "validation.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line)["status"] for line in checks], ["accepted"] * 3)
            with self.assertRaises(FileExistsError):
                NuScenesRecorder(output, source_dataset=source, source_scene=scene)

            failed_output = Path(folder) / "failed"
            failed = NuScenesRecorder(failed_output, source_dataset=source, source_scene=scene)
            with self.assertRaisesRegex(ValueError, "timestamp mismatch"):
                failed.write_sensor_frame(replace(expected, reference_timestamp_us=0))
            error = json.loads((failed_output / "validation.jsonl").read_text())
            self.assertEqual(error["sample_token"], expected.frame_id)
            self.assertEqual(error["status"], "failed")
            self.assertFalse((failed_output / "v1.0-test").exists())
