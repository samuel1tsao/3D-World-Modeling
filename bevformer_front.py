"""Run a front-camera ablation of the official BEVFormer-tiny checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from pyquaternion import Quaternion

from sensor_frames import record_transform, sensor_record, transform_points


def front_camera_geometry(dataset, sample):
    # Find where the car was when each sensor recorded its data.
    camera = sensor_record(dataset, sample, "CAM_FRONT")
    lidar = sensor_record(dataset, sample, "LIDAR_TOP")
    camera_cal = dataset.get("calibrated_sensor", camera["calibrated_sensor_token"])
    lidar_cal = dataset.get("calibrated_sensor", lidar["calibrated_sensor_token"])
    camera_pose = dataset.get("ego_pose", camera["ego_pose_token"])
    lidar_pose = dataset.get("ego_pose", lidar["ego_pose_token"])

    # Line up the predicted boxes with the car's position when the photo was taken.
    lidar_to_rig = (np.linalg.inv(record_transform(camera_pose))
                    @ record_transform(lidar_pose) @ record_transform(lidar_cal))
    intrinsics = np.eye(4)
    intrinsics[:3, :3] = camera_cal["camera_intrinsic"]
    lidar_to_image = intrinsics @ np.linalg.inv(record_transform(camera_cal)) @ lidar_to_rig

    # Fill in the car's position and direction using the dataset.
    can_bus = np.zeros(18)
    rotation = Quaternion(lidar_pose["rotation"])
    forward = rotation.rotate([1, 0, 0])
    yaw = np.arctan2(forward[1], forward[0]) % (2 * np.pi)
    can_bus[:3] = lidar_pose["translation"]
    can_bus[3:7] = rotation.elements
    can_bus[-2:] = yaw, np.rad2deg(yaw)

    return camera, lidar_to_rig, lidar_to_image, can_bus


def run_front_bevformer(dataset, sample, checkout, checkpoint):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("BEVFormer-tiny requires an NVIDIA CUDA environment with MMCV ops")

    sys.path.insert(0, str(checkout))
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet.datasets.pipelines import Compose
    from mmdet3d.core.bbox import get_box_type
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.bevformer.modules.spatial_cross_attention import (
        SpatialCrossAttention,
    )

    # Load the saved six-camera model first, then set it up to use one camera.
    config = Config.fromfile(str(checkout / "projects/configs/bevformer/bevformer_tiny.py"))
    config.model.pretrained = None
    config.model.train_cfg = None
    config.model.video_test_mode = False
    model = build_model(config.model, test_cfg=config.get("test_cfg"))
    load_checkpoint(model, str(checkpoint), map_location="cpu", strict=True)

    # The front camera is first in the saved model, so keep the settings at index zero.
    transformer = model.pts_bbox_head.transformer
    transformer.cams_embeds = torch.nn.Parameter(transformer.cams_embeds[:1].detach().clone())
    transformer.num_cams = 1
    # Tell each part that reads camera data to expect just one image.
    for module in transformer.encoder.modules():
        if isinstance(module, SpatialCrossAttention):
            module.num_cams = 1
    model = model.cuda().eval()

    camera, lidar_to_rig, lidar_to_image, can_bus = front_camera_geometry(dataset, sample)
    image_path = Path(dataset.get_sample_data_path(camera["token"]))
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    # Prepare the photo the same way it was prepared when the model learned.
    box_type, box_mode = get_box_type("LiDAR")
    example = Compose(config.test_pipeline)(dict(
        img_filename=[str(image_path)],
        lidar2img=[lidar_to_image],
        scene_token=sample["scene_token"],
        can_bus=can_bus,
        box_type_3d=box_type,
        box_mode_3d=box_mode,
        img_fields=[],
    ))
    # Pass the photo as a batch of one so the model doesn't drop the image-count axis.
    image = example["img"][0].data.cuda()
    metadata = example["img_metas"][0].data
    with torch.no_grad():
        result = model(return_loss=False, img=[image], img_metas=[[metadata]])[0]["pts_bbox"]

    # Save boxes whose centers are inside the photo and line them up with the other sensors.
    predictions = []
    boxes = result["boxes_3d"]
    if len(boxes):
        centers = boxes.gravity_center.numpy()
        projected = np.column_stack((centers, np.ones(len(centers)))) @ lidar_to_image.T
        u, v, z = projected[:, :3].T
        visible = (z > 0.1) & (u >= 0) & (u < camera["width"] * z)
        visible &= (v >= 0) & (v < camera["height"] * z)
        for corners, score, label in zip(
            boxes.corners.numpy()[visible], result["scores_3d"][visible].tolist(),
            result["labels_3d"][visible].tolist(),
        ):
            predictions.append(dict(
                category=config.class_names[label],
                score=score,
                corners_m=transform_points(corners, lidar_to_rig).tolist(),
            ))
    return dict(frame_id=sample["token"], boxes=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--sample-token", required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = NuScenes(version=args.version, dataroot=str(args.data_root), verbose=False)
    sample = dataset.get("sample", args.sample_token)
    result = run_front_bevformer(dataset, sample, args.checkout.resolve(), args.checkpoint.resolve())
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
