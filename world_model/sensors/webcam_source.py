"""Discover the CyberTrack H5 on Thor and stream its images until capture stops."""
import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from world_model.sensors.camera_image import CameraImage
from world_model.sensors.sensor_reading import SensorReading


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
    if not camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")):
        raise OSError("CyberTrack H5 could not enable MJPEG")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not camera.set(cv2.CAP_PROP_CONVERT_RGB, 0):
        raise OSError("CyberTrack H5 could not disable automatic MJPEG decoding")
    logging.info("Live MJPEG camera %s (uncalibrated)", device)


def read_image(camera: cv2.VideoCapture) -> SensorReading:
    """Copy the compressed packet before OpenCV can reuse its buffer."""
    ok, packet = camera.read()
    timestamp_us = time.time_ns() // 1000
    if not ok or packet is None or not packet.size:
        raise OSError("No image from CyberTrack H5. Check USB and restart live capture.")

    if packet.dtype != np.uint8 or packet.squeeze().ndim != 1:
        raise OSError("Expected a raw MJPEG packet from CyberTrack H5")
    image = CameraImage(packet.tobytes())
    if image.encoding != "jpeg":
        raise OSError("Expected a JPEG image from CyberTrack H5")

    # Display-only estimates. The camera looks forward from the rig origin.
    height, width = image.height, image.width
    intrinsics = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]])
    mount = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
    return SensorReading(
        channel="camera",
        timestamp_us=timestamp_us,
        data=image,
        sensor_to_rig=mount,
        calibration_version="webcam-uncalibrated",
        camera_intrinsics=intrinsics,
    )
