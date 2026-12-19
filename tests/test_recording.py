"""Round-trip the local mini dataset when available."""
import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from world_model.adapters import load_nuscenes_dataset, read_sensor_frame, scene_frame_count
from world_model.__main__ import run_capture
from world_model.sensors.recording import NuScenesRecorder
from world_model.sensors.nuscenes_source import read_nuscenes_frames


ROOT = Path(__file__).resolve().parents[1] / "data" / "nuscenes"


@unittest.skipUnless((ROOT / "v1.0-mini" / "sample.json").is_file(), "nuScenes mini unavailable")
class RecordingTests(unittest.TestCase):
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
                self.assertEqual(actual.capture_timestamps_us, expected.capture_timestamps_us)
                for field in ("image_rgb", "camera_intrinsics", "rig_to_camera", "lidar_points_xyz_m",
                              "lidar_intensity", "radar_points_xyz_m", "radar_velocity_xyz_mps"):
                    np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            self.assertEqual(scenes[-1].title, actual.frame_id)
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
