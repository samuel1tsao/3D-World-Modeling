"""Readable frame summaries for capture runs without a disk recorder."""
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
        "Sensor frame summary (log only)\n"
        "  Frame ID: %s\n"
        "  Reference time: %s us\n"
        "  Capture times: %s\n"
        "  Camera RGB: shape=%s, dtype=%s\n"
        "  Radar XYZ:  shape=%s, dtype=%s\n"
        "  LiDAR XYZ:  shape=%s, dtype=%s\n"
        "  Camera intrinsics: %s\n"
        "  Rig-to-camera transform: %s\n"
        "  Calibration version: %s",
        frame.frame_id, frame.reference_timestamp_us, timestamps,
        frame.image_rgb.shape, frame.image_rgb.dtype,
        frame.radar_points_xyz_m.shape, frame.radar_points_xyz_m.dtype,
        frame.lidar_points_xyz_m.shape, frame.lidar_points_xyz_m.dtype,
        frame.camera_intrinsics.tolist(), frame.rig_to_camera.tolist(),
        frame.calibration_version or "unavailable",
    )
