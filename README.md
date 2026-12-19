# 3D World Modeling

Use Python 3.11 and install the dependencies with `python -m pip install -r requirements.txt`.
Run `python -m world_model --capture mock` to see one mock frame reach both consumers.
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

[run_capture](world_model/__main__.py) sets up the bus, subscriptions and three
tasks. The [publisher](world_model/sensors/publisher.py) puts each frame into two
[queues](world_model/pubsub.py) on one asyncio loop. Publication returns
immediately. [Two tasks](world_model/sensors/consumers.py) run writes and
scene conversion on worker threads. The scene callback runs on the capture loop.
[`write_sensor_frames`](world_model/sensors/consumers.py) consumes the recording
subscription. It calls the supplied `write_sensor_frame` function once per
frame, such as `NuScenesRecorder.write_sensor_frame`. The world consumer reads
its own subscription, builds a scene, and calls `handle_scene` with that scene.

- The recorder writes in order. A full queue (100 waiting frames by default)
  stops capture and reports an incomplete recording.
- The world keeps the newest waiting frame. The command reports how many it
  skipped. Both queues drain when the source ends normally.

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
