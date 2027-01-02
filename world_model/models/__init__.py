"""Model inference implementations."""
from .model_inference import ActiveModel, ModelInference
from .bevformer import BEVFormer
from .yolo_depth import ImageDetection, YoloLidar

# Keep the original import for callers supplying their own depth detections.
YoloDepthAnything = YoloLidar
