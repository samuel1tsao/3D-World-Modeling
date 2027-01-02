"""Available model choices and the weights needed to build each one."""
from pathlib import Path

from .yolo_depth import YoloLidar, YoloMetricDepth, load_yolo_depth, load_yolo_metric_depth

MODEL_OPTIONS = {
    "none": "None",
    "yolo_depth_baseline": "YOLO + Depth Anything (pretrained)",
    "yolo_depth_finetuned": "YOLO + Depth Anything (fine-tuned)",
    "yolo_lidar": "YOLO + LiDAR (requires LiDAR)",
}


def load_model(name: str, weights: Path) -> YoloLidar | YoloMetricDepth:
    """Build the requested model from its configured detector and depth weights."""
    if name == "yolo_lidar":
        return load_yolo_depth(weights)
    if name == "yolo_depth_baseline":
        return load_yolo_metric_depth(weights / "yolo11n.pt")
    if name == "yolo_depth_finetuned":
        depth = weights / "depth_anything_v2_metric_outdoor_small_nuscenes"
        if not depth.is_dir():
            raise FileNotFoundError(f"Missing fine-tuned depth weights: {depth}")
        return load_yolo_metric_depth(weights / "yolo11n_nuscenes.pt", depth)
    raise ValueError(f"Unknown model: {name}")
