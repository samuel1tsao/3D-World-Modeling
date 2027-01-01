"""Readable frame summaries for capture and playback."""
import logging

from world_model.adapters import SensorFrame

logger = logging.getLogger(__name__)


def log_sensor_frame(frame: SensorFrame) -> None:
    """Log metadata and array dimensions for one received frame."""
    timestamps = ", ".join(
        f"{channel}={timestamp} us"
        for channel, timestamp in frame.capture_timestamps_us.items()
    )
    logger.info(
        "Sensor frame summary\n"
        "  Frame ID: %s\n"
        "  Reference time: %s us\n"
        "  Capture times: %s\n"
        "  Camera: %s %dx%d, %d bytes\n"
        "  Radar XYZ:  shape=%s, dtype=%s\n"
        "  LiDAR XYZ:  shape=%s, dtype=%s\n"
        "  Camera intrinsics: %s\n"
        "  Rig-to-camera transform: %s\n"
        "  Calibration version: %s",
        frame.frame_id, frame.reference_timestamp_us, timestamps,
        frame.camera_image.encoding, frame.camera_image.width, frame.camera_image.height, len(frame.camera_image.data),
        frame.radar_points_xyz_m.shape, frame.radar_points_xyz_m.dtype,
        frame.lidar_points_xyz_m.shape, frame.lidar_points_xyz_m.dtype,
        frame.camera_intrinsics.tolist(), frame.rig_to_camera.tolist(),
        frame.calibration_version or "unavailable",
    )
