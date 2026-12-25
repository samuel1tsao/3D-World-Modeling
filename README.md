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
    B -->|Optional ordered queue| R[Recorder consumer]
    R --> L[Frame log and optional export]
    B -->|Latest frame| M[ModelConsumer.run]
    M -->|Sensors without labels on worker thread| I[ModelInference.predict]
    I -->|Predicted Scene| W[WorldBuilder.build]
    M -->|Original frame with optional labels| W
    W -->|Scene with separate labels and predictions| V[Viewer or terminal]
```

[run_capture](world_model/__main__.py) subscribes the model consumer and any configured writer before starting the
[publisher](world_model/pipeline/publisher.py). Each consumer runs as an asyncio task.
For each accepted frame the [model consumer](world_model/models/consumer.py) calls inference
and [world building](world_model/world/builder.py) sequentially on one worker thread.
The recorder uses a separate worker call. When the source ends, the publisher closes
the bus and capture waits for all active queues to drain.

| If model processing is busy with F1 when F2 and F3 arrive | What happens |
| --- | --- |
| [Recorder](world_model/recording/consumer.py) | Writes F1, F2 and F3 in order. Overflow stops capture after 100 waiting frames by default. |
| Model consumer | Finishes F1, drops pending F2 and builds F3. Radar and occupancy stay together. |

## How the viewer connects

```mermaid
sequenceDiagram
    participant App as main
    participant UI as WebViewer or MatplotlibViewer
    participant Replay as ViewerPlayback
    participant Capture as run_capture
    App->>Capture: Start background worker with selected viewer
    App->>UI: Call run on main thread
    UI->>Replay: Request frame 12
    Replay->>Capture: Yield SensorFrame 12
    Capture->>UI: receive_scene with Scene 12, SensorFrame 12 and processing time
    UI->>UI: Render matching result on foreground thread
    UI-->>App: Return on close
    App->>Capture: Cancel pending reads and join worker
```

Both [Matplotlib](world_model/viewer/matplotlib_viewer.py) and
[web](world_model/viewer/web_viewer.py) implement [Viewer](world_model/viewer/viewer_interface.py).
The background worker calls `receive_scene` after world building. Matplotlib
queues the scene for its UI timer. The web viewer keeps the latest matching
image, sensor data and geometry together. A finite source or an error triggers
`finish` so the browser can show the last result and stream status.

**Processing** measures worker dispatch, optional inference and world building
from the time the model consumer takes a frame until the result is ready.
**Result age at server** measures time since that result reached the web viewer
at the time of a live poll. Both use a monotonic server clock. Sensor acquisition,
queue delay, transfer and browser rendering are outside the processing measurement.

| Mode | What advances the source | Display |
| --- | --- | --- |
| Explore nuScenes | Space to play or pause, arrows to step, slider to seek | Matplotlib or web viewer |
| Capture mock or nuScenes | Source yields frames automatically | Terminal |
| Web preview | Mock or live sensors push readings | Latest complete frame. [Hardware adapter](world_model/sensors/live_source.py) pending. |

## Live web preview

```mermaid
flowchart LR
    Main[main] -. background thread .-> A[Frame assembler]
    Main -. calling thread .-> W[WebViewer]
    A -->|SensorFrame| B[FrameBus]
    B -->|Latest pending frame| M[ModelConsumer with WorldBuilder]
    M -->|Scene and matching SensorFrame| P[WebPreview]
    W -->|Read latest pair| P
    W -->|HTTP response| Browser
```

After setup, test the browser without hardware using
`python -m world_model --capture mock --web --model none`. Open the printed
localhost URL. The mock source sends a black camera image and fixed points
twice per second. Watch the update counter and sensor timestamps advance.
The default terminal mock capture still generates one frame.

For physical sensors, implement [read_live_sensor_readings](world_model/sensors/live_source.py)
and use `python -m world_model --capture live --web --model none`.
An unconfigured adapter reports an error. There is no fallback to mock data.

Preview starts no recorder. It replaces the oldest pending frame if processing
falls behind. Browser polling defaults to 2 Hz (`--fps`) and skips encoding
unchanged frames. Use `--count 10` to stop after ten assembled frames and
keep the last preview available. Ctrl+C stops the server and capture worker.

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
model_input = replace(frame, annotations=None) if frame.annotations is not None else frame
predictions = model.predict(model_input) if model else None
scene = builder.build(frame, predictions)
```

The model shares the sensor arrays with the original frame. [WorldBuilder](world_model/world/builder.py)
keeps dataset labels in `Scene.ground_truth_boxes` and predicted boxes in `Scene.boxes`.
Missing or disabled labels give `None`. A labelled frame with no visible objects gives `()`.
Only predicted boxes and points fill the occupancy grid. If inference is off or returns
`None`, both viewers can still show the sensors and available labels without a grid.

Choose `DEFAULT_MODEL` in [the run defaults](world_model/__main__.py) or override it for one run.

```shell
python -m world_model --viewer --model ground_truth
python -m world_model --viewer --model none
python -m world_model --viewer --model yolo_depth
```

Use `--annotations` or `--no-annotations` to show or hide labels independently of the model.
Labels are enabled by default except with `--model none`.

| Model option | Behavior |
| --- | --- |
| ground_truth (default) | Shorthand for `--model none --annotations`. Shows dataset boxes without running inference. |
| none | Skips inference and shows sensors alone by default. |
| [yolo_lidar](world_model/models/yolo_depth.py) | YOLO11n detects objects. The model returns LiDAR points projected into the central half of each detection. This sparse estimate can include background points. |
| [yolo_depth_baseline](world_model/models/yolo_depth.py) | Camera only. Pretrained YOLO11n (COCO) detects objects and pretrained metric Depth Anything V2 gives their distance. Each detection becomes a box of its class's average size, facing forward. |
| [yolo_depth](world_model/models/yolo_depth.py) | Same as `yolo_depth_baseline`, with YOLO11n and Depth Anything fine-tuned on nuScenes. Also detects trailers, construction vehicles, barriers and traffic cones. |
| [bevformer](world_model/models/bevformer.py) | Returns rig-frame boxes. Configure `BEVFORMER_BACKEND` in `__main__.py` with a calibrated predictor before CLI selection. |

YOLO needs `data/weights/yolo11n.pt`. Git ignores it, so download it once from the
repository root. Ultralytics creates the folder and saves the file there.

```sh
python -c "from ultralytics import YOLO; YOLO('data/weights/yolo11n.pt')"
```

Depth Anything remains available in the
[image baseline notebook](notebooks/sensor_frame_exploration.ipynb). `yolo_lidar` uses
LiDAR for metric depth and loads only the detector.

`yolo_depth_baseline` downloads `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` from
Hugging Face on first use. `yolo_depth` needs two fine-tuned files that git ignores. Download
them from the [yolo-depth-nuscenes-v1 release](https://github.com/samuel1tsao/3D-World-Modeling/releases/tag/yolo-depth-nuscenes-v1)
and unzip into `data/weights/`, so it holds:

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
For a read-only browser view of a completed recording, run:

```shell
python -m world_model --replay --web --model none
```

Open the printed local URL, normally http://127.0.0.1:8765. Use the slider,
Previous, Next and Play to inspect the camera and top-down radar and LiDAR.
Use **Source** to switch between **nuScenes dataset**, **Saved recordings** and
**Live sensors** in the same browser tab. nuScenes uses the server's
`--data-root` and `--version`, with a scene picker for that dataset.
Selecting Live sensors starts the configured [live sensor adapter](world_model/sensors/live_source.py).
Switching to a stored source cancels capture and closes the adapter. Selecting
Live sensors again opens a fresh stream. The server shares one live feed across tabs.
Use the **Recording** picker to open another completed capture from the
`recorder/` folder. **Refresh recordings** picks up newly completed runs.
The recording you opened from the command line is also available in the picker,
including a custom folder passed to `--replay`.
The clock shows elapsed time and total duration from the first through the
last sample. Changing `--fps` changes playback speed while the clock follows
the recorded timestamps.

Select **Download recording (ZIP)** in web replay to save the completed
recording you're viewing. Extract the ZIP into its own folder and pass that
folder to `--replay`. The server uses temporary disk space to package the ZIP
and serves one request at a time, so frame requests wait for a download to finish.

To remove a completed capture under `recorder/`, select it and choose
**Delete recording**. The confirmation names the capture and offers **Cancel**
and **Delete permanently**. After deletion, the viewer opens another saved run
or shows an empty library.

In playback and live preview, toggle LiDAR, radar, predicted occupancy, ground truth and
predicted boxes independently above the top view. The browser redraws the
current frame and keeps your choices as frames advance. Box toggles affect
only the outlines. The counts still show how many boxes are in range.
Occupancy is unavailable when the frame has no grid.

The browser shows ground truth in green and predicted boxes in amber. Each count
reflects the visible range. To inspect labelled nuScenes Mini frames, run
`python -m world_model --viewer --web --scene scene-0061 --model ground_truth`.
Switch to `--model yolo_depth` to see predicted occupancy alongside labels.
This model produces points, so the predicted box count stays at zero.
The builder applies `--max-range` before sampling LiDAR with `--lidar-stride`.
Pass a recording folder after `--replay` to select a particular run, or
`--web-port` to choose a different local port. Press Ctrl+C in the terminal
to stop the server.

```mermaid
flowchart LR
    Main[main] -. starts .-> HTTP[WebViewer HTTP server]
    Main -. starts background pipeline .-> Capture[run_capture]
    Browser -->|Recording and frame index| HTTP
    HTTP -->|Queue frame request| Playback[ViewerPlayback]
    Playback -->|Read selected recording| Capture
    Capture -->|Matching request result| HTTP
    HTTP --> Browser
```

For example, selecting frame 2 of an older recording queues that recording
and frame index through `ViewerPlayback`. The HTTP handler waits up to 30
seconds for the matching request. The server listens on localhost, so access
from another machine needs an SSH tunnel.

For local development, install `watchfiles` in your project environment and
run the normal viewer command through it:

```shell
python -m pip install watchfiles
python -m watchfiles "python -m world_model --replay --web --model none --web-port 8768" world_model
```

`watchfiles` restarts the viewer when Python or HTML files under `world_model/`
change. The browser reloads when the server is ready and reopens a recording
selected in the picker. Press Ctrl+C in the terminal to stop both processes.
For normal operation on Thor, run the viewer directly with
`python -m world_model --replay --web`.

### Deploy the viewer to Thor

```mermaid
flowchart LR
    Local[Bash in local checkout] -->|Default: SSH browser tunnel| Service[Viewer systemd service]
    Local -->|Deploy: archive via SSH over Tailscale| Thor[Thor staging folder]
    Thor -->|Validate and swap Python package| Service[Viewer systemd service]
    Service -->|Responds on localhost| Health[HTTP health check]
    Health -->|On failure| Restore[Restore previous package]
```

Run the deployment from Git Bash on Windows or Bash on Linux with OpenSSH and
`tar` available. Upload and activation share one SSH connection.
For an existing viewer service, the command uses the project's directory
configured in the unit. If the service is absent, it looks for one checkout
under the SSH user's home directory. Use `--root` to select a checkout or
`--service` to use a different systemd unit.
The default target is `sam@100.107.49.117` and the default viewer port is 8765.
Deployments use `world-model-viewer.service` when it exists and fall back to
`thor-world-dashboard.service` for Thor's original setup.

```bash
bash deploy/deploy-thor-viewer.sh             # View the existing service
bash deploy/deploy-thor-viewer.sh --deploy    # Deploy origin/main, then view
bash deploy/deploy-thor-viewer.sh --snapshot  # Deploy the working copy, then view
```

Open [the tunneled viewer](http://127.0.0.1:8765/) after signing in and keep the
terminal open. Use `--local-port` if port 8765 is taken on your computer. Use
`--no-open` when a deployment should exit after its health check.

To migrate Thor's existing user service and deploy the local snapshot in one run:

```bash
bash deploy/deploy-thor-viewer.sh --migrate-service --snapshot
```

This preserves the old unit file and disables its autostart after the new service
passes the health check. The new unit starts the viewer in replay mode and reuses
the recording library from the old dashboard's startup command.
If migration fails, the command restores the old package
and starts the old service again if it was running. To roll back a successful
migration later, stop and disable `world-model-viewer.service`, restore the
printed package backup, and start `thor-world-dashboard.service` again. Enable the
old service again if it previously started automatically.

`--deploy` fetches `origin/main` and archives `world_model/` from
the exact commit it prints. This updates the remote-tracking branch while
preserving your checkout and local edits. Use `--snapshot` to deploy your working
copy, including edits and new non-ignored files. A dry run lists the selected
files or prints the tunnel URL and skips SSH. A dry run with `--deploy` still
fetches GitHub. The view-only and snapshot dry runs work offline.
If `origin/main` predates the web viewer, use `--snapshot` to test your local
viewer until those changes are merged.

The same script runs on Thor to activate the upload. It uses Thor's existing
dependencies and leaves data and recordings in place.
SSH password login normally prompts once. For an
existing system service, pass `--system --service <name>` with
passwordless permission to manage that unit. Use `--python` if Python is
outside the project's `.venv/bin/python`.

On a first deployment with an unused viewer port, the command creates
and starts a user service for the web viewer in replay mode. A system service
or a user service with lingering enabled can keep running after SSH logout.
See the [systemd loginctl documentation](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html#enable-linger%20%5BUSER%E2%80%A6%5D).
The command waits
for the viewer's HTTP endpoint after restart. If restart or the check fails,
it restores the previous package and starts the old service if it was running.
On success, the command prints the backup directory. To roll back manually,
stop that viewer service, move the current `world_model` folder aside, rename
the printed `previous` folder to `world_model` at the project root, and start
the service again.

### Replay from an editor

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
