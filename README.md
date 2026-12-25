# 3D World Modeling

Explore nuScenes in 3D or run capture from the terminal. Each source publishes the same **`SensorFrame`** event.

## Architecture

```mermaid
flowchart TB
    Main[main] -. selects inference model .-> I
    C[run_capture] -. creates and starts ModelConsumer .-> M
    C -. starts background tasks .-> P & R
    D[nuScenes with optional annotations] --> P[publish_sensor_frames]
    A[Assembled mock or live frames] --> P
    P -->|SensorFrame| B[FrameBus]
    B -->|Ordered queue| R[Recorder consumer]
    R --> L[Frame log and optional export]
    B -->|Latest frame| M[ModelConsumer.run]
    M -->|Worker thread| I[ModelInference.predict]
    I -->|Predicted Scene| W[WorldBuilder.build]
    M -->|Same SensorFrame| W
    W -->|Combined Scene with grid| V[Viewer or terminal]
```

[run_capture](world_model/__main__.py) subscribes two consumers before starting the
[publisher](world_model/pipeline/publisher.py). Each consumer runs as an asyncio task.
For each accepted frame the [model consumer](world_model/models/consumer.py) calls inference
and [world building](world_model/world/builder.py) sequentially on one worker thread.
The recorder uses a separate worker call. When the source ends, the publisher closes
the bus and capture waits for both queues to drain.

| If model processing is busy with F1 when F2 and F3 arrive | What happens |
| --- | --- |
| [Recorder](world_model/recording/consumer.py) | Writes F1, F2 and F3 in order. Overflow stops capture after 100 waiting frames by default. |
| Model consumer | Finishes F1, drops pending F2 and builds F3. Radar and occupancy stay together. |

## How the viewer connects

```mermaid
sequenceDiagram
    participant App as main
    participant UI as SceneViewer
    participant Replay as ViewerPlayback
    participant Capture as run_capture
    App->>UI: Create controls on the UI thread
    App->>Capture: Start background capture with optional model
    UI->>Replay: Request frame 12
    Replay->>Capture: Yield SensorFrame 12
    Capture->>Replay: Model consumer queues Scene 12
    UI->>Replay: Timer checks for completed scenes
    Replay-->>UI: Return Scene 12
    UI->>UI: Draw if frame 12 is still selected
    UI->>Replay: Close playback
    Capture-->>App: Finish queued work and exit
```

The [viewer](world_model/viewer/viewer.py) sends frame requests and draws scenes.
[Playback](world_model/viewer/playback.py) handles the handoff. Only the inference consumer calls the model.

| Mode | What advances the source | Display |
| --- | --- | --- |
| Explore nuScenes | Space to play or pause, arrows to step, slider to seek | Interactive 3D viewer |
| Capture mock or nuScenes | Source yields frames automatically | Terminal |
| Live capture | Hardware pushes readings | Terminal only. [Hardware adapter](world_model/sensors/live_source.py) pending. |

## Quick start

From the repository root, use Python 3.11 and install dependencies with
`python -m pip install -r requirements.txt`. Mock capture and the synthetic viewer
work immediately. For real sensor data, [set up nuScenes Mini](#set-up-nuscenes-mini).

| Try it | Command |
| --- | --- |
| Trace one frame through recording and world update | `python -m world_model --capture mock` |
| Open a synthetic 3D scene without a dataset | `python -m world_model --synthetic` |
| Explore nuScenes mini from `data/nuscenes` | `python -m world_model --viewer --scene scene-0061` |

### Set up nuScenes Mini

Start with the 10-scene sample dataset (4.17 GB download). Git ignores `data/`.

1. Run `python -m jupyterlab notebooks/sensor_frame_exploration.ipynb`.
2. Run the first two code cells in order. They locate the project and download
   and extract Mini into `data/nuscenes/`. The setup skips an existing installation.
   If you prefer a manual download, extract [v1.0-mini.tgz](https://www.nuscenes.org/data/v1.0-mini.tgz)
   into the same folder.
3. Check that `data/nuscenes/` directly contains `maps/`, `samples/`, `sweeps/`
   and `v1.0-mini/sample.json`. In a terminal at the repository root, run

```sh
python -m world_model --list-scenes
python -m world_model --viewer --scene scene-0061
```

The list should show 10 scenes, including `scene-0061` with 39 frames.
Press Space in the viewer to play or pause.

### Set up the full nuScenes dataset (optional)

1. Sign in or register on the [nuScenes download page](https://www.nuscenes.org/download).
   Select nuScenes **Trainval** and download the metadata and all sensor data
   parts. For the complete dataset, also download **Test** metadata and sensor data.
2. Extract all archives into a shared folder such as `data/nuscenes-full/`.
   Merge the sensor folders so `samples/`, `sweeps/` and `maps/` sit alongside
   `v1.0-trainval/` and, if downloaded, `v1.0-test/`.
3. Pass the dataset root and version on each run. The defaults still select Mini.

```sh
python -m world_model --data-root data/nuscenes-full --version v1.0-trainval --list-scenes
python -m world_model --data-root data/nuscenes-full --version v1.0-trainval --viewer --scene scene-0061
```

To list Test scenes, replace `v1.0-trainval` with `v1.0-test` in the first command.

### Configure a run

Run `python -m world_model` or start [world_model/__main__.py](world_model/__main__.py)
from your editor. The default `"viewer"` mode opens nuScenes paused on the first frame.
Press Space to play or pause, or use the arrow keys to step through frames.

Use `python -m world_model --capture nuscenes` to record without opening the viewer.
You can also edit the run defaults at the top of the file.
With `DEFAULT_MODE = "nuscenes"` and `DEFAULT_RECORD_TO = None`, each Run saves a new
timestamped folder and prints its path in the terminal. Use `python -m world_model --replay`
to view the latest completed run without changing your defaults.
Set `DEFAULT_MODE` to `"viewer"`, `"replay"`, `"synthetic"`, `"list-scenes"`, `"mock"` or `"nuscenes"`.
The `"live"` adapter is still pending.

For example, set `DEFAULT_MODE = "mock"` and `DEFAULT_COUNT = 3` to capture three mock frames.
Run `python -m world_model --viewer --frame 12` to open the viewer at frame 12
for one run. The viewer ignores `DEFAULT_COUNT` and `DEFAULT_RECORD_TO`.

## How readings become one frame

```mermaid
flowchart LR
    S[Mock or live source] -->|SensorReading| A[assemble_sensor_frames]
    A -->|Each reading| B[FrameAssembler]
    B -->|Synchronous check and copy| V[SensorReading.validated_snapshot]
    V -->|Valid snapshot| M[Match time and calibration]
    V -->|Invalid| R[Report and skip]
    M -->|Complete set| F[Yield SensorFrame]
    A -. starts background task .-> E[Expire unmatched readings]
```

The [assembler](world_model/sensors/frame_assembly.py) accepts channels in any order.
It calls [`validated_snapshot`](world_model/sensors/sensor_reading.py) before updating
the channel timestamp or replacing a pending reading. A rejected reading can be
retried at the same timestamp. A background task checks every 100 ms for readings
waiting at least one second and stops when the stream closes.

For example, the [mock source](world_model/sensors/mock_source.py) yields camera,
radar and LiDAR readings at 0, 3 and 8 ms. They share a calibration version and
fit within the default 50 ms window, so the third reading completes the frame.
[nuScenes](world_model/sensors/nuscenes_source.py) already provides complete samples.

### Shared geometry

| Mock LiDAR point | Coordinates in meters |
| --- | --- |
| Sensor measurement · `raw_lidar_points_xyz_m` | `[1, 0, 0]` |
| After [mounting transform](world_model/geometry/transforms.py) · `lidar_points_xyz_m` | `[1, 0, 2.1]` |

Published arrays are read-only. Models can use both coordinate systems.
Display range and LiDAR stride do not change model inputs. The adapter attaches available labels to `SensorFrame.annotations` before publication.

## Model inference and occupancy

`main` calls `select_inference_model` once per run. `run_capture` creates a
`ModelConsumer` with that model and a `WorldBuilder`, then starts its `run` task.
For each frame, the consumer runs two synchronous calls on a background worker.

```python
predictions = model.predict(frame) if model else None
scene = builder.build(frame, predictions)
```

Both calls use [Scene](world_model/geometry/scene.py). For example, GroundTruth returns a
scene with one box for each annotated car or other object. [WorldBuilder](world_model/world/builder.py)
fills their footprints on the grid, then adds camera, radar and LiDAR geometry for display.
Only predicted geometry fills the grid. The viewer draws both panels from the same scene.
With no predictions (`None`), it shows the sensors without a grid.

Choose `DEFAULT_MODEL` in [the run defaults](world_model/__main__.py) or override it for one run.

```shell
python -m world_model --viewer --model ground_truth
python -m world_model --viewer --model none
python -m world_model --viewer --model yolo_depth
```

| Model | What it returns |
| --- | --- |
| [ground_truth](world_model/models/ground_truth.py) (default) | Returns annotated 3D boxes without loading weights. A labelled empty frame has an all-unknown grid. Missing annotations leave the grid unavailable. |
| none | Bypasses inference and shows sensor data. The older flags `--annotations` and `--no-annotations` select ground truth and none respectively. |
| [yolo_depth](world_model/models/yolo_depth.py) | YOLO11n detects objects. The model returns LiDAR points projected into the central half of each detection. This sparse estimate can include background points. |
| [yolo_depth_baseline](world_model/models/yolo_depth.py) | Camera only. Pretrained YOLO11n (COCO) detects objects and pretrained metric Depth Anything V2 gives their distance. Each detection becomes a box of its class's average size, facing forward. |
| [yolo_depth_nuscenes](world_model/models/yolo_depth.py) | Same as `yolo_depth_baseline`, with YOLO11n and Depth Anything fine-tuned on nuScenes. Also detects trailers, construction vehicles, barriers and traffic cones. |
| [bevformer](world_model/models/bevformer.py) | Returns rig-frame boxes. Configure `BEVFORMER_BACKEND` in `__main__.py` with a calibrated predictor before CLI selection. |

YOLO needs `data/weights/yolo11n.pt`. Git ignores it, so download it once from the
repository root. Ultralytics creates the folder and saves the file there.

```sh
python -c "from ultralytics import YOLO; YOLO('data/weights/yolo11n.pt')"
```

Depth Anything remains available in the
[image baseline notebook](notebooks/sensor_frame_exploration.ipynb). `yolo_depth` uses
LiDAR for metric depth and loads only the detector.

`yolo_depth_baseline` downloads `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` from
Hugging Face on first use. `yolo_depth_nuscenes` needs two fine-tuned files that git ignores. Get
them from whoever trained them and place them as shown:

| File | Contents |
| --- | --- |
| `data/weights/yolo11n_nuscenes.pt` | YOLO11n fine-tuned on nuScenes camera images (10 nuScenes classes) |
| `data/weights/depth_anything_v2_metric_outdoor_small_nuscenes/` | Depth Anything V2 folder fine-tuned with LiDAR depth (`config.json`, weights, image-processor settings) |

Compare models on a nuScenes validation scene (`scene-0103` or `scene-0916`). The fine-tuned
models trained on the other Mini scenes, including the default `scene-0061`.

The right panel shows forward up, cyan radar returns and the white ego vehicle.
Coral cells are occupied and dark cells are unknown. Radar remains a separate overlay.
The per-frame grid covers 50 m in each direction at 0.25 m resolution by default.
Set `DEFAULT_BUILDER = WorldBuilder(grid_range_m=50, cell_size_m=0.25)` to adjust it.
The viewer crops the display to `--max-range` (45 m by default).

Multi-camera checkpoints require additional calibrated views. Try the interface without weights below.

```python
from world_model.__main__ import main
from world_model.geometry.transforms import camera_pose_in_rig
from world_model.models import BEVFormer

def inspect_frame(frame):
    print(frame.frame_id, camera_pose_in_rig(frame).position_m)
    return []  # No predicted boxes in this example.

main(["--capture", "mock"], model=BEVFormer(inspect_frame))
```

[ModelInference.predict](world_model/models/interface.py) returns a Scene with the input
frame ID or None. Pass `handle_scene=results.append` to `run_capture` and read
`results[-1].occupancy_grid` for the matching grid. Passing a model to `main`
overrides model selection. After a model error or frame mismatch the consumer
logs the failure and delivers the sensor scene.

## Record and reopen nuScenes data

After [setting up nuScenes Mini](#set-up-nuscenes-mini), capture three frames and open the latest completed recording.

```shell
python -m world_model --capture nuscenes --scene scene-0061 --count 3
python -m world_model --replay
```

Each nuScenes capture creates `recorder/YYYY_MM_DD_HHMMSS/` under the project root
using local time. Runs started in the same second get suffixes like `_1`.
Capture prints the exact replay command. To revisit a particular run, use its folder name
in place of the example below.

```shell
python -m world_model --replay recorder/2026_12_20_090405 --frame 1
```

Replay reads the recorded scene automatically. Press Space to play or pause.
To replay from your editor, set `DEFAULT_MODE = "replay"` in
[the run defaults](world_model/__main__.py). Leave `DEFAULT_REPLAY_FROM = RECORDING_ROOT`
to open the latest completed run, or set `DEFAULT_REPLAY_FROM = RECORDING_ROOT / "2026_12_20_090405"`
to pin a specific recording. Running `--replay` without a path always opens the latest run.
For a custom output path, capture with `--record-to exports/drive` and reopen with
`--replay exports/drive`. Automatic selection only scans timestamped folders under `RECORDING_ROOT`.

```mermaid
flowchart LR
    S[nuScenes keyframes] --> R[Recorder]
    R --> D[Unannotated v1.0-test dataset]
    D --> V[Reopen in viewer]
    R --> L[validation.jsonl]
```

The [recorder](world_model/recording/recorder.py) copies front camera, front radar and roof LiDAR keyframes,
calibration, poses and map data. It rebuilds sample links and excludes intermediate sweeps.
Recordings contain raw sensor inputs and omit ground-truth annotations. Replay supports
sensor visualization and models that use those inputs.
The validation log records sample checks, timestamp checks and write failures when writable.
Only successful exports publish the version folder. Mock and live disk encoding remain pending.
