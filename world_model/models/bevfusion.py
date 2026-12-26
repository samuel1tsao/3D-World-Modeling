"""Run the BEVFusion checkpoint on the camera and LiDAR supplied by a SensorFrame."""
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from world_model import Box3D, Scene
from world_model.adapters import SensorFrame
from world_model.geometry.transforms import transform_points

if TYPE_CHECKING:
    import torch

MMDET3D = Path(__file__).resolve().parents[2] / "mmdetection3d"
MODEL_NAME = "bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d"
CONFIG = MMDET3D / "projects/BEVFusion/configs" / f"{MODEL_NAME}.py"
CHECKPOINT = MMDET3D / "checkpoints" / f"{MODEL_NAME}-5239b1af-mmcv.pth"


def load_checkpoint_weights(checkpoint: Path) -> dict[str, "torch.Tensor"]:
    """Read the official MMEngine checkpoint or its tensor-only MMCV conversion."""
    import torch
    from mmengine.logging import HistoryBuffer

    # The upstream training history includes NumPy statistics alongside the tensors.
    metadata_types = [
        HistoryBuffer, np.core.multiarray._reconstruct, np.core.multiarray.scalar,
        np.ndarray, np.dtype, np.dtypes.Float64DType, np.dtypes.Int64DType,
    ]
    with torch.serialization.safe_globals(metadata_types):
        return torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]


def _frame_inputs(frame: SensorFrame, lidar_to_rig: np.ndarray) -> dict:
    from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints

    lidar_xyz = frame.raw_lidar_points_xyz_m
    if lidar_xyz is None:
        lidar_xyz = transform_points(frame.lidar_points_xyz_m, np.linalg.inv(lidar_to_rig))

    # Checkpoint features are x, y, z, intensity and time lag in seconds.
    # The streamed scan is current (zero lag). Some sources omit intensity.
    points = np.zeros((len(lidar_xyz), 5), dtype=np.float32)
    points[:, :3] = lidar_xyz
    if frame.lidar_intensity is not None:
        points[:, 3] = frame.lidar_intensity

    intrinsic = np.eye(4, dtype=np.float32)
    intrinsic[:3, :3] = frame.camera_intrinsics
    lidar_to_camera = (frame.rig_to_camera @ lidar_to_rig).astype(np.float32)
    return dict(
        sample_idx=frame.frame_id,
        img=[frame.image_rgb],
        ori_shape=frame.image_rgb.shape[:2],
        cam2img=intrinsic[None],
        lidar2cam=lidar_to_camera[None],
        cam2lidar=np.linalg.inv(lidar_to_camera)[None],
        lidar2img=(intrinsic @ lidar_to_camera)[None],
        points=LiDARPoints(points, points_dim=5),
        box_type_3d=LiDARInstance3DBoxes,
    )


class BEVFusion:
    """Apply the surround-view checkpoint using the frame's front view and single scan."""

    def __init__(self, checkpoint: Path = CHECKPOINT, *,
                 device: str = "cuda:0", min_confidence: float = 0.3):
        from mmdet3d.apis import init_model
        from mmengine.dataset import Compose

        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1")
        # The checkpoint already includes the image backbone.
        weights = load_checkpoint_weights(checkpoint)
        self.model = init_model(CONFIG, device=device, cfg_options={"model.img_backbone.init_cfg": None})
        self.model.load_state_dict(weights)
        self.classes = self.model.cfg.class_names
        pipeline = self.model.cfg.test_dataloader.dataset.pipeline
        # SensorFrame already contains decoded measurements. Keep the checkpoint's
        # image augmentation, point range filter and input packing.
        file_loaders = {"BEVLoadMultiViewImageFromFiles", "LoadPointsFromFile", "LoadPointsFromMultiSweeps"}
        self.pipeline = Compose([step for step in pipeline if step.type not in file_loaders])
        self.min_confidence = min_confidence

    def predict(self, frame: SensorFrame) -> Scene:
        import torch
        from mmengine.dataset import pseudo_collate

        if frame.sensor_to_rig is None or "lidar" not in frame.sensor_to_rig:
            raise ValueError("BEVFusion requires the frame's LiDAR-to-rig transform")
        lidar_to_rig = frame.sensor_to_rig["lidar"]
        inputs = _frame_inputs(frame, lidar_to_rig)
        with torch.inference_mode():
            sample = self.pipeline(inputs)
            if len(sample["inputs"]["points"]) == 0:
                raise ValueError("BEVFusion requires a LiDAR return within the model range")
            batch = pseudo_collate([sample])
            detections = self.model.test_step(batch)[0].pred_instances_3d
            hits = detections[detections.scores_3d >= self.min_confidence]
            corners = hits.bboxes_3d.corners.cpu().numpy()
            labels = hits.labels_3d.tolist()
        boxes = tuple(Box3D(transform_points(points, lidar_to_rig), label=self.classes[label])
                      for points, label in zip(corners, labels))
        return Scene(frame_id=frame.frame_id, boxes=boxes)
