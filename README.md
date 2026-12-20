# 3D World Modeling

Use Python 3.11 and install the dependencies with `python -m pip install -r requirements.txt`.
Run `python -m world_model --capture mock` to see one mock frame reach the recorder and world consumer.
The recorder logs every frame, including its ID, timestamps, array shapes and
calibration. The world consumer prints the scene ID. Add `--record-to exports/drive`
to save a replayable nuScenes recording. The current writer supports copying
original nuScenes captures. Writing mock or live captures requires a sensor file
and pose encoder and currently reports that limitation.

```mermaid
flowchart LR
    A[Mock readings] --> R[Match camera, radar and LiDAR]
    R -->|SensorFrame| B[Frame bus]
    N[nuScenes reader] -->|SensorFrame| B
    B -->|Ordered queue| D[Write frame]
    B -->|Latest frame| W[Build 3D scene]
    W --> UI[Viewer]
    B -->|Latest frame| M[Optional inference]
    M --> P[Predictions by frame ID]
```

[The frame assembler](world_model/sensors/frame_assembly.py) validates and matches mock readings.
It copies borrowed buffers before the sensor can reuse them. Missing or invalid
readings raise warnings. A periodic check expires incomplete captures even
when the sensor goes quiet.

For a new reader, start with `assemble_sensor_frames` in
[frame_assembly.py](world_model/sensors/frame_assembly.py).
Its `combined_sensor_readings` input is one async iterable of `SensorReading`
objects from all three channels. The mock generator in `sensor_stream.py`
supplies them in sequence. A hardware adapter must combine device input into
this stream before calling the assembler.
Each iteration calls `FrameWorker.add_sensor_reading` immediately. The worker keeps one
pending reading per channel. With camera at 1,000,000 µs, radar at
1,003,000 µs and LiDAR at 1,008,000 µs, the 8,000 µs span fits the default
50,000 µs limit. The third call returns a frame and clears the pending readings.
`assemble_sensor_frames` yields that frame to `run_capture`.

When the source waits for input, an async task on the same event loop checks for
expired readings. It sleeps between checks. The check runs every 100 ms by default and removes readings that
have waited at least one second. Capture timestamps determine matching.
Elapsed time on the loop clock determines expiry. Ending iteration cancels
the task and reports any remaining readings.

`read_nuscenes_frames` in [nuscenes_source.py](world_model/sensors/nuscenes_source.py)
takes a different path. The nuScenes adapter already returns
a complete frame for each sample. Replay loads each sample on a worker thread
and yields it to the same `run_capture` caller.

The capture command selects its source with `--capture mock`, `--capture
nuscenes` or `--capture live`. The [live adapter](world_model/sensors/live_source.py)
defines the hardware integration point. It currently reports that live sensors
are unconfigured. Implement it to yield a combined stream of `SensorReading`
objects from the camera, radar and LiDAR.

## One frame, independent consumers

[run_capture](world_model/__main__.py) starts one task per subscriber, then starts
the [publisher](world_model/sensors/publisher.py). On the capture loop,
`FrameBus.publish` puts the same frame into each [queue](world_model/pubsub.py)
without waiting for processing. Each task sends its blocking work to a worker thread.

| Subscriber | Work | When the queue fills |
| --- | --- | --- |
| [Recorder](world_model/sensors/consumers.py) | Call `write_sensor_frame(frame)` in order | Stop capture and report incomplete recording after 100 waiting frames by default |
| [World](world_model/sensors/consumers.py) | Build a scene, then call `handle_scene(scene)` | Replace the waiting frame with the latest |
| [Inference](world_model/models/consumer.py) | Call `model.predict(frame)`, then optionally `handle_predictions(predictions)` | Replace the waiting frame with the latest |

The two callbacks run on the capture loop and should return quickly. If inference
is busy with F1 when F2 and F3 arrive, it processes F3 next. Recording still gets
all three. The world has its own queue and can display F3 before F1 predictions
arrive. On normal shutdown, capture waits for all active consumers to drain.

## Exploration and live capture

[`main`](world_model/__main__.py) creates the [viewer](world_model/viewer.py)
on the Matplotlib thread. It separately starts capture on a background thread
and waits for the consumers to finish when the window closes.

```mermaid
flowchart LR
    UI[Viewer] -->|Request frame| P[Dataset playback]
    P -->|SensorFrame| B[FrameBus]
    B --> R[Recorder]
    B --> I[Optional inference]
    B --> W[World update]
    W -->|Scene| Q[Display queue]
    Q -->|UI timer| UI
```

The [playback adapter](world_model/viewer_playback.py) handles frame requests
and queues completed scenes. Only the inference consumer receives the model
from `run_capture`.

Live capture uses the same consumers as frames arrive. The live hardware adapter
is currently unconfigured and the capture command runs without a graphical
viewer. A live display can subscribe to world updates without playback controls.

## Shared geometry

Both readers use [transform_points](world_model/geometry/transforms.py) to
convert sensor coordinates into rig coordinates once per frame. For example,
the mock LiDAR measures `[1, 0, 0]` m in `raw_lidar_points_xyz_m`. Its mounting
height adds 2.1 m, so `lidar_points_xyz_m` contains `[1, 0, 2.1]` m.
The same convention applies to radar. Published arrays are read-only.

Models can use the RGB image, sensor coordinates, full rig points or shared
helpers such as `camera_pose_in_rig` and `project_points`. Only scene construction
applies viewer range limits, LiDAR stride and optional annotation boxes.

## Optional prediction models

Supply a [PredictionModel](world_model/models/interface.py) to enable the third
subscription. This example exercises the interface without downloading weights.

```python
from world_model.__main__ import main
from world_model.geometry.transforms import camera_pose_in_rig
from world_model.models import BEVFormer

def inspect_frame(frame):
    print(frame.frame_id, camera_pose_in_rig(frame).position_m)
    return []  # No predicted boxes in this example.

main(["--capture", "mock"], model=BEVFormer(inspect_frame))
```

- [YoloDepthAnything](world_model/models/yolo_depth.py) accepts a function
  that takes the RGB array and returns image detections with relative depth.
  [The notebook baseline](notebooks/image_baseline.py) demonstrates that computation.
- [BEVFormer](world_model/models/bevformer.py) accepts a function that takes
  a `SensorFrame` and returns `Box3D` objects in rig coordinates in meters.
  A multi-camera backend still needs additional calibrated views from the reader.

Both adapters are skeletons. Supply a loaded backend in Python. The default
command leaves inference disabled. To collect results, pass
`handle_predictions=results.append` to `run_capture` with an empty list named
`results`. Each `Predictions` carries the input frame ID. Model errors and
mismatched IDs are logged and skipped. The viewer receives only scenes.

## Record and reopen nuScenes data

Place nuScenes mini in `data/nuscenes`. Choose a new output directory.

```shell
python -m world_model --capture nuscenes --scene scene-0061 --count 3 --record-to exports/drive
python -m world_model --data-root exports/drive --version v1.0-test --scene scene-0061
```

[The recorder](world_model/sensors/recording.py) uses the sample ID to copy
the original front camera, front radar and roof LiDAR keyframes. It preserves
calibration, poses and the map, then rebuilds the sample links. The result
uses the unannotated `v1.0-test` layout and excludes intermediate sweeps.
`validation.jsonl` records sample and timestamp checks and write failures
when the disk is writable. Only a successful run publishes the version folder.

This writer requires the original nuScenes dataset. Mock readings exercise
frame delivery in memory. Live hardware recording still needs original sensor
files and pose metadata.

## Viewer

Run `python -m world_model --synthetic` without a dataset, or
`python -m world_model` for nuScenes mini. Use Space to play or pause,
the arrow keys to step, and the slider to seek. The interactive viewer still
requests frames from the shared capture pipeline. The recording consumer logs
each loaded frame to the terminal. The world consumer builds scenes in the
background and the UI draws completed scenes on the Matplotlib thread. Playback
waits for the current scene before advancing, and seeking selects a new frame.
