"""Open completed recordings and nuScenes scenes on demand and read their sensor frames."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING

from world_model.adapters import SensorFrame, load_nuscenes_dataset, read_sensor_frame, scene_frame_count
from world_model.adapters.sensor_frames import resolve_scene
from world_model.recording.recording_library import RECORDING_VERSION, completed_recordings

if TYPE_CHECKING:
    from nuscenes.nuscenes import NuScenes


class RecordedScene:
    """One scene with its original dataset, even if the next request selects a different scene."""

    def __init__(self, dataset: NuScenes, name: str, recording_name: str | None = None):
        self.dataset = dataset
        self.name = name
        self.recording_name = recording_name
        self.total_frames = scene_frame_count(dataset, name)

    def scene_names(self) -> list[str]:
        return [scene["name"] for scene in self.dataset.scene]

    def time_bounds_us(self) -> tuple[int, int]:
        """Read sample times from the index without opening camera or point cloud files."""
        scene = resolve_scene(self.dataset, self.name)
        first = self.dataset.get("sample", scene["first_sample_token"])
        last = self.dataset.get("sample", scene["last_sample_token"])
        return first["timestamp"], last["timestamp"]

    async def read_frame(self, index: int) -> SensorFrame:
        """Load one frame on a worker thread so the pipeline event loop can keep running."""
        return await asyncio.to_thread(read_sensor_frame, self.dataset, self.name, index)

    async def read_frames(self, count: int | None = None) -> AsyncIterator[SensorFrame]:
        """Stream consecutive frames through the pipeline without website requests."""
        limit = self.total_frames if count is None else min(count, self.total_frames)
        for index in range(limit):
            yield await self.read_frame(index)


class RecordedSceneReader:
    """Keep one saved run and the nuScenes dataset open across repeated frame requests."""

    def __init__(self, recordings_root: Path, nuscenes_root: Path, nuscenes_version: str):
        self.recordings_root = recordings_root
        self._nuscenes_root = nuscenes_root
        self._nuscenes_version = nuscenes_version
        self._recording: RecordedScene | None = None
        self._nuscenes: NuScenes | None = None

    def recording_names(self) -> list[str]:
        return [folder.name for folder in completed_recordings(self.recordings_root)]

    def open_recording(self, name: str | None = None) -> RecordedScene | None:
        """Default to the newest completed run. Recheck the library before using a cached run."""
        folders = completed_recordings(self.recordings_root)
        if name is None:
            if not folders:
                return None
            folder = folders[0]
        else:
            folder = next((item for item in folders if item.name == name), None)
            if folder is None:
                raise FileNotFoundError("Recording is unavailable")
        if self._recording is None or self._recording.recording_name != folder.name:
            dataset = load_nuscenes_dataset(folder, RECORDING_VERSION)
            if len(dataset.scene) != 1:
                raise ValueError("Expected a single recorded scene")
            self._recording = RecordedScene(dataset, dataset.scene[0]["name"], folder.name)
        return self._recording

    def forget_recording(self) -> None:
        """A deleted recording name may be reused by a later capture."""
        self._recording = None

    def open_nuscenes_scene(self, name: str) -> RecordedScene:
        if self._nuscenes is None:
            self._nuscenes = load_nuscenes_dataset(self._nuscenes_root, self._nuscenes_version)
        return RecordedScene(self._nuscenes, name)
