# 3D sensor data and validation feature plan

Use nuScenes as the first data source for a generic 3D object pipeline. The plan has four independently usable features. Both lookups use the same recording and frame identity, so a viewer or model pipeline can join sensor data and annotations when needed.

Create a new notebook, [`sensor_frame_exploration.ipynb`](notebooks/sensor_frame_exploration.ipynb), with one section for each feature below. The notebook is the interactive entry point for the reusable Python functions. Keep [`nuscenes_front_exploration.ipynb`](notebooks/nuscenes_front_exploration.ipynb) as the reference for checking projections.

## 1. Read core sensor data from nuScenes

Implement `read_sensor_frame(scene, frame)`. Treat a nuScenes scene as a recording. Accept a scene name or token and an exact keyframe index or sample token. Return a source-neutral `frame_id` and reference timestamp. For nuScenes, use the sample token as the ID so callers can identify the resolved frame consistently.

Return a `SensorFrame` with the image, radar and lidar points, per-sensor capture timestamps, and calibration. Start with `CAM_FRONT`, `RADAR_FRONT`, and `LIDAR_TOP`. Normalize point coordinates to meters in the rig frame at the camera timestamp using sensor extrinsics and capture-time ego poses. Keep radar velocity and lidar intensity as optional fields. Include camera intrinsics and the rig-to-camera transform for projection. Report missing channels with the scene and frame identifiers.

The shared frame format also serves as the input contract for a future reader for our own recordings. That reader supplies its own sensor timestamps, calibration, and mounting geometry.

## 2. Display generic image, radar, and lidar data

Implement `display_sensor_frame(frame)` using only the shared frame object. In the new notebook, show the raw image, separate radar and lidar overlays colored by camera depth, and a top-down point view in rig coordinates. Show the sensor time offsets so timing differences are visible during inspection. Use the provided calibration for every projection.

Verify the overlays against the existing notebook for a known nuScenes frame. Check a fixture with a shifted and rotated camera to verify that the same viewer works with a different mounting position.

## 3. Read validation annotations from nuScenes

Implement `read_frame_annotations(scene, frame)` using the same frame resolver. Return a `FrameAnnotations` object keyed by the same `frame_id`, without decoding image or point-cloud files.

For each object, include its source class, instance ID, 3D box center, dimensions and orientation, and global position in the nuScenes scene's map coordinate system. Also provide the box in the same rig frame as the sensor data and the distance in meters from the camera center to the box center. Keep source classes available for configurable mapping to model classes. Distinguish a frame with zero annotated objects from a source where annotations are unavailable.

## 4. Display validation annotations

Implement `display_frame_annotations(annotations, sensor_frame=None)`. Show a per-object table with class, distance, and global position, plus a top-down view of oriented boxes. When given the matching sensor frame, project the 3D boxes onto the camera image and show the class and distance for visible objects. Let the notebook toggle the annotations while keeping the selected recording and frame fixed.

Verify box positions and classifications against the devkit for the same keyframe, and check the distance calculation with a fixture whose camera and box centers are known.
