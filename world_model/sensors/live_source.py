"""Discover the CyberTrack H5 on Thor and stream its images until capture stops."""
import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path

import cv2
import numpy as np

from world_model.adapters import SensorFrame
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.sensor_reading import SensorReading


async def live_sensor_frames(count: int | None = None) -> AsyncGenerator[SensorFrame, None]:
    """Discover working sensors once and assemble frames until capture stops."""
    camera = read_camera()
    try:
        # The H5 is the only live device supported today. Require a real image.
        first_image = await anext(camera)
        active_channels = {first_image.channel}
        height, width = first_image.data.shape[:2]
        logging.info("Active sensors %s, camera %dx%d", sorted(active_channels), width, height)

        async def readings() -> AsyncIterator[SensorReading]:
            # Keep the image we used for discovery as the first frame.
            yield first_image
            async for image in camera:
                yield image

        frames = assemble_sensor_frames(readings(), active_channels=active_channels)
        async with aclosing(frames):
            async for frame in frames:
                yield frame
                if count is not None:
                    count -= 1
                    if count == 0:
                        break
    finally:
        # Closing the stream waits for any pending USB read, then releases the camera.
        await camera.aclose()


async def read_camera() -> AsyncGenerator[SensorReading, None]:
    """Use one worker so the camera opens, reads and closes in order."""
    loop = asyncio.get_running_loop()
    camera = cv2.VideoCapture()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="webcam") as worker:
        try:
            await loop.run_in_executor(worker, open_webcam, camera)
            while True:
                image = await loop.run_in_executor(worker, read_image, camera)
                yield image
        finally:
            # A pending USB read must finish before we release the device.
            await loop.run_in_executor(worker, camera.release)


def open_webcam(camera: cv2.VideoCapture) -> None:
    """Find the H5 by its USB name because Linux can change the video number."""
    device = next(Path("/dev/v4l/by-id").glob("usb-*CyberTrack_H5*-video-index0"), None)
    if device is None:
        raise OSError("CyberTrack H5 not found. Check the USB connection on Thor.")

    if not camera.open(str(device.resolve()), cv2.CAP_V4L2):
        raise OSError(f"Cannot open {device}. Check permissions and other camera users.")
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    logging.info("Live camera %s (uncalibrated)", device)


def read_image(camera: cv2.VideoCapture) -> SensorReading:
    """Timestamp one USB image on arrival and convert OpenCV's BGR pixels to RGB."""
    ok, bgr = camera.read()
    timestamp_us = time.time_ns() // 1000
    if not ok or bgr is None or not bgr.size:
        raise OSError("No image from CyberTrack H5. Check USB and restart live capture.")

    # Display-only estimates. The camera looks forward from the rig origin.
    height, width = bgr.shape[:2]
    intrinsics = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]])
    mount = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
    return SensorReading(
        channel="camera",
        timestamp_us=timestamp_us,
        data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        sensor_to_rig=mount,
        calibration_version="webcam-uncalibrated",
        camera_intrinsics=intrinsics,
    )
