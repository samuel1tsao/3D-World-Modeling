# 3D World Modeling

Explore nuScenes in 3D, capture live sensor frames, or replay saved runs. Every source publishes the same **`SensorFrame`** event.

**Contents:** [Setup & Quick Start](#setup--quick-start) · [Architecture](#architecture) · [How Each Stage Works](#how-each-stage-works) · [Recording & Replay](#recording--replay)

---

## Setup & Quick Start

Use **Python 3.11** from the repository root:

```sh
python -m pip install -r requirements.txt
```

Run [world_model/__main__.py](world_model/__main__.py) directly in your IDE or start the same website from the repository root:

```sh
python -m world_model
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). **Saved recordings** opens the latest completed run or an empty library. **Model** starts at **None**. You can start without a camera, dataset or weights.

Use **Source** to switch to **Live sensors** or **nuScenes dataset**. Choose a scene, frame and model in the website. Remove old launch arguments from IDE run configurations. Machine settings live in [config.py](world_model/config.py).

### 1. Set up nuScenes Mini

1. Start JupyterLab and run the first two code cells of `notebooks/sensor_frame_exploration.ipynb` (4.17 GB download into `data/nuscenes/`, ignored by Git).
   - Manual alternative: extract [v1.0-mini.tgz](https://www.nuscenes.org/data/v1.0-mini.tgz) into `data/nuscenes/` so `maps/`, `samples/`, `sweeps/`, and `v1.0-mini/sample.json` sit directly inside it.
2. Select **nuScenes dataset** in the website. The scene picker should show 10 scenes. Select `scene-0061` and check that the viewer shows 39 frames.

<details>
<summary><strong>Full nuScenes dataset (optional)</strong></summary>

1. Sign in at the [nuScenes download page](https://www.nuscenes.org/download) and download **Trainval** (and optionally **Test**) metadata and sensor parts.
2. Extract everything into one folder such as `data/nuscenes-full/` so `samples/`, `sweeps/`, and `maps/` sit alongside `v1.0-trainval/` (and `v1.0-test/`).
3. Set `NUSCENES_ROOT` to that folder and `NUSCENES_VERSION` to `v1.0-trainval` or `v1.0-test` in [config.py](world_model/config.py). Set `NUSCENES_SCENE` to a scene in that split and restart the website.

</details>

### 2. Connect or deploy to Thor

```mermaid
flowchart LR
    Local[Bash in local checkout] -->|Default: SSH tunnel| Service[Viewer systemd service]
    Local -->|--deploy or --snapshot<br/>archive via SSH over Tailscale| Thor[Thor staging folder]
    Thor -->|Validate & swap world_model| Service
    Service -->|localhost health check| Health{OK?}
    Health -->|No| Restore[Restore previous package]
```

Run from Git Bash on Windows or Bash on Linux (requires OpenSSH and `tar`). Default target is `sam@100.107.49.117` on port `8765`:

```bash
bash deploy/deploy-thor-viewer.sh             # Tunnel & view the running service
bash deploy/deploy-thor-viewer.sh --deploy    # Deploy origin/main, then view
bash deploy/deploy-thor-viewer.sh --snapshot  # Deploy local working copy, then view
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) and keep the terminal open. Select **Live sensors** to check the camera.

<details>
<summary><strong>Thor service migration, flags & manual rollback</strong></summary>

- **Service selection:** Uses `world-model-viewer.service` if present, falling back to `thor-world-dashboard.service`. Uses the project directory configured in the unit, or finds one checkout under the SSH user's home directory.
- **Common flags:** `--root <dir>`, `--service <name>`, `--system` (for system units with passwordless management), `--python <path>` (if not `.venv/bin/python`), `--local-port <port>`, `--no-open` (exit after health check).
- **Deploy behavior:** `--deploy` fetches `origin/main` and archives `world_model/` from that exact commit without modifying your checkout; `--snapshot` uploads your working copy including non-ignored edits. Dry runs skip SSH (though `--deploy` still fetches GitHub). Data and recordings stay untouched.
- **Migrate Thor's legacy dashboard service:**
  ```bash
  bash deploy/deploy-thor-viewer.sh --migrate-service --snapshot
  ```
  Preserves the old unit, disables its autostart after the health check passes, and reuses the old recording library path. On failure, it restores the previous package and restarts the old service.
- **Launcher upgrade:** For an existing user service with viewer flags, deployment writes a systemd drop-in named `90-world-model.conf` that launches without flags and sets the port and recording root. System units with flags require an administrator to update the launcher first.
- **Manual rollback:** Stop the viewer service, move `world_model` aside, rename the printed `previous` backup folder to `world_model` at the project root, and start the service again. If the upgrade created a launcher drop-in, remove that drop-in and run `systemctl --user daemon-reload` before restarting the old code. (To roll back a migration, stop/disable `world-model-viewer.service`, restore the backup, and re-enable/start `thor-world-dashboard.service`.)
- **Background persistence:** A system service or a user service with [systemd lingering](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html#enable-linger%20%5BUSER%E2%80%A6%5D) enabled continues running after SSH logout.

</details>

---

## Architecture

The website uses the same frame pipeline for all three sources. Dashed arrows show setup and control calls. Solid arrows show data flow.

```mermaid
flowchart TB
    Config[config.py] -. startup defaults .-> Main[main]
    Main -. configures .-> Session[run_website]
    Session -. starts .-> HTTP[serve_website]
    HTTP -. dispatches requests .-> V[WebsiteControls]
    Session -. creates .-> Live[LiveCaptureSession]
    V -. selects a stored frame .-> N
    V -. preview and recording controls .-> Live
    Session -. starts stored frame pipeline .-> Worker[start_frame_pipeline_in_thread]
    Live -. starts live pipeline on demand .-> Worker
    Live -. opens .-> L
    Worker -. runs on a dedicated thread .-> C[run_capture]
    C -. starts background tasks .-> P & R & M

    subgraph Sources["Data Sources (choose one)"]
        N[nuScenes / Replay]
        L[Live MJPEG camera<br/>Adesso CyberTrack H5]
    end

    N & L --> P[publish_sensor_frames]
    P -->|SensorFrame| B[FrameBus]

    B -->|Recording subscription<br/>ordered queue, capacity 100| R[RecordingConsumer.run]
    R --> Out[Sensor files]

    B -->|Inference subscription<br/>latest frame only| M[InferenceConsumer.run]
    M -->|No labels, worker thread| I[ActiveModel.predict]
    I -->|Predicted Scene| W[WorldBuilder.build]
    M -->|Original frame + labels| W
    W -->|Scene + SensorFrame + timing| Receiver[SceneReceiver.receive_scene]
    Receiver -->|Stored frame| V
    Receiver -->|Live frame| Preview[WebPreview]
    Preview -->|Latest snapshot| V
```

[run_website](world_model/__main__.py) creates the shared active model, stored frame requests and [LiveCaptureSession](world_model/live_capture_session.py). The website handles controls on the main thread. Each active pipeline runs on its own [background thread](world_model/pipeline/frame_pipeline.py).

- **Live sensors** opens the camera on demand. The session owns one live pipeline at a time, sharing the active model and world builder with the stored frame pipeline.
- **Record** reserves a recording folder, closes preview and reopens the camera with a recorder attached. **Stop** drains accepted frames, publishes a successful run and restarts preview. A failed recording stays out of the library.
- **Application shutdown** joins the pipeline threads before closing the model loader. Shutting down during capture releases the camera without publishing an unfinished recording. Use **Stop** before quitting to save the run.

### Frame distribution

[run_capture](world_model/pipeline/frame_pipeline.py) creates one frame bus per pipeline and starts the publisher and consumers as separate asyncio tasks. It subscribes inference on every run and recording only when a recorder is supplied.

1. The [frame publisher](world_model/pipeline/frame_publisher.py) reads complete `SensorFrame` objects from the source and calls `FrameBus.publish()`.
2. The [frame bus](world_model/pipeline/frame_bus.py) puts a reference to the same frame in each eligible queue without waiting for processing. Each consumer reads its own `FrameSubscription` with `async for frame in subscription`.
3. The inference consumer runs prediction and [world building](world_model/world/world_builder.py) together on a worker thread. With **None** selected it still builds the sensor scene. The recording consumer writes on a separate worker call. When the source ends, the bus closes and both consumers drain their remaining frames.

| If busy with F1 when F2 & F3 arrive | Behavior |
| --- | --- |
| **[Recording consumer](world_model/recording/recording_consumer.py)** | Writes accepted frames in order. Live recording skips frames inside the configured interval before they reach the queue. If another eligible frame arrives while the queue is full (`RECORDER_CAPACITY`), capture stops and accepted writes drain before the overflow is reported. |
| **[Inference consumer](world_model/models/inference_consumer.py)** | Finishes **F1**, drops pending **F2**, and builds **F3** so radar and occupancy stay paired. |

The pipeline calls [SceneReceiver.receive_scene](world_model/pipeline/scene_receiver.py) synchronously on its background thread after each worker call returns. For example, [WebPreview](world_model/user_interface/web_preview.py) keeps the latest live result until the browser requests it. [WebsiteControls](world_model/user_interface/website_controls.py) matches a stored result to the waiting request. Neither path waits for the browser to draw the scene.

**Live recording** saves the first complete frame immediately. The [recorder subscription](world_model/pipeline/frame_bus.py) then accepts the first frame at least `RECORDING_INTERVAL_S` after the previous saved frame, using camera timestamps. The default of `0.5` seconds limits recording to at most two frames per second. Set it to `0` in [config.py](world_model/config.py) to save every frame. Gaps in sensor data stay gaps in the recording.

**Live sensors** still delivers frames to the model and preview pipeline as the camera produces them. **nuScenes dataset** and **Saved recordings** read the frame requested by the website. Choosing a different model keeps the source open.

---

## How Each Stage Works

### Live frame assembly & geometry

```mermaid
flowchart LR
    P[publish_sensor_frames] -. requests frames .-> L[live_sensor_frames]
    L -. starts camera reads .-> S[V4L2 camera worker]
    S -->|SensorReading with JPEG bytes| L
    L -->|First reading and subsequent readings| A[assemble_sensor_frames]
    A -->|Each reading| F[FrameAssembler]
    F -->|Validate and copy mutable arrays| V[validated_snapshot]
    V -->|Valid| M[Match time & calibration<br/>50 ms window]
    V -->|Invalid| X[Report & skip]
    M -->|Complete SensorFrame via live_sensor_frames| P
    A -. 100 ms background task .-> E[Expire readings >= 1 s old]
```

- [FrameAssembler](world_model/sensors/frame_assembly.py) keeps the latest pending reading per active sensor, validates snapshots before replacing anything, and consumes matched readings on each yielded frame.
- [live_sensor_frames](world_model/sensors/live_sensor_frame_stream.py) opens the camera stream when the publisher requests its first frame. It uses the first reading to identify the active channel, passes that same reading to the assembler, and closes both streams when capture stops.
- [webcam_source.py](world_model/sensors/webcam_source.py) finds the Adesso CyberTrack H5 under `/dev/v4l/by-id` and runs USB reads and release on one worker thread. The webcam is the only live sensor, so each image completes a frame with empty LiDAR/radar arrays. Intrinsics are estimated for display.
- [RecordedScene.read_frames](world_model/sensors/recorded_scene_reader.py) streams complete nuScenes samples in sequence for pipeline runs without the website. Tests use [simulated readings](tests/sensor_fixtures.py).

| Shared coordinate frames (published arrays are read-only) | Example LiDAR point (m) |
| --- | --- |
| Sensor frame · `raw_lidar_points_xyz_m` | `[1, 0, 0]` |
| Vehicle rig frame ([transforms.py](world_model/geometry/transforms.py)) · `lidar_points_xyz_m` | `[1, 0, 2.1]` |

The [sensor exploration notebook](notebooks/sensor_frame_exploration.ipynb) uses [plot_sensor_scene](notebooks/plot_sensor_scene.py) to draw sensor data and annotations with Matplotlib. The website draws scenes in the browser.

### Camera images

The camera worker requests MJPEG with OpenCV automatic decoding disabled. It copies each packet once before the driver can reuse its buffer. [CameraImage](world_model/sensors/camera_image.py) reads the image format and dimensions from the header. Live capture, nuScenes and saved recordings all expose the original bytes as `frame.camera_image.data`.

- The recording worker writes the bytes unchanged. Older PNG recordings still open.
- The web server sends the full image and its media type for each requested preview. The browser decodes it. This uses more bandwidth than the previous 960 × 540 thumbnails.
- Models call `frame.camera_image.decode_rgb()` when they need pixels. Detection and depth estimation share one RGB array per prediction. The frame keeps only the compressed image. For existing notebook code, `frame.image_rgb` decodes on each access.

### Model inference & occupancy

```mermaid
flowchart LR
    F[SensorFrame<br/>with optional annotations] --> Strip[Copy without annotations]
    Strip --> Pred[model.predict]
    F --> Build[WorldBuilder.build]
    Pred -->|Predicted boxes / points| Build
    Build --> Scene[Scene<br/>ground_truth_boxes vs. boxes<br/>+ occupancy_grid]
```

[WorldBuilder](world_model/world/world_builder.py) calls the [occupancy rasterizer](world_model/world/occupancy_rasterizer.py) to turn predictions into an [OccupancyGrid](world_model/geometry/occupancy_grid.py). The grid stores the resulting cells and their spatial scale.

Dataset labels go to `Scene.ground_truth_boxes` (`None` if missing/disabled, `()` if empty); model outputs go to `Scene.boxes`. Only **predicted** boxes and points fill the occupancy grid (default: `50 m` range at `0.25 m` cells, cropped in the viewer to `MAX_RANGE_M = 45`). If inference fails or returns `None`, viewers still render raw sensors and available labels.

Use the website's **Ground truth** toggle to hide or show annotations independently of the selected model.

### Website model selector

Choose **Model** beside **Source**. The default **None** skips inference. Dataset labels are independent, so ground-truth boxes can still be visible.

| Model | Required inputs |
| --- | --- |
| YOLO + Depth Anything (pretrained) | Camera image, YOLO11n weights and pretrained metric depth |
| YOLO + Depth Anything (fine-tuned) | Camera image and the two nuScenes release weights below |
| YOLO + LiDAR | Camera image, YOLO11n weights and LiDAR returns. A webcam alone produces no predicted points. |

```mermaid
flowchart LR
    App[run_website] -. creates once .-> Active[ActiveModel]
    Web[WebsiteRequestHandler] -->|Request a model change| Active
    Active -. background load .-> Loader[load_model]
    Loader -->|Ready model| Active
    Live[Live inference consumer] -->|predict| Active
    Stored[Recorded frame inference consumer] -->|predict| Active
```

[ActiveModel](world_model/models/model_inference.py) owns the selected model for all sources and tabs. The website requests changes and reads status. Both pipelines use the same `predict(frame)` contract. Calls on one model take turns because live and stored frames can arrive concurrently.

For example, switching from YOLO + LiDAR to fine-tuned depth starts the [model loader](world_model/models/model_loader.py) on a background thread. The previous model stays available until loading succeeds. An error leaves it active and the website displays the reason. A prediction already in progress can finish on the previous model while new frames use the replacement.

Selecting **None** disables inference without loading weights. Switching keeps live capture and recording running. On nuScenes and saved recordings the browser requests the displayed frame again. The application waits for the loader thread to finish on shutdown.

### Camera-only YOLO with metric depth

The Python loader [load_yolo_metric_depth](world_model/models/yolo_depth.py) combines YOLO detections with Depth Anything V2. Choose **YOLO + LiDAR** to estimate depth from LiDAR returns instead.

For the pretrained model, place YOLO11n weights at `data/weights/yolo11n.pt`. The depth loader downloads `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` on first use. For the fine-tuned model, extract the [nuScenes release](https://github.com/samuel1tsao/3D-World-Modeling/releases/tag/yolo-depth-nuscenes-v1) into `data/weights/`.

```python
from pathlib import Path
from world_model.models.yolo_depth import load_yolo_metric_depth

weights = Path("data/weights")
model = load_yolo_metric_depth(weights / "yolo11n.pt")

# To use the fine-tuned pair instead, replace the line above with this call.
# model = load_yolo_metric_depth(
#     weights / "yolo11n_nuscenes.pt",
#     weights / "depth_anything_v2_metric_outdoor_small_nuscenes",
# )
```

Call `model.predict(frame)` with a calibrated `SensorFrame`. The model uses the median valid depth near each detection's center to place a box in rig coordinates. Box sizes are class averages and headings face forward. An empty scene means no detection produced a usable box.

### Website structure

The [application](world_model/__main__.py) connects the browser controls to the frame pipelines. The website uses native JavaScript modules and CSS with no separate build step.

| Responsibility | Files |
| --- | --- |
| Local HTTP routes, request checks, downloads and public assets | [web_server.py](world_model/user_interface/web_server.py) |
| Source selection and matching pipeline results to requests | [website_controls.py](world_model/user_interface/website_controls.py) |
| Camera bytes, timestamps and top-view geometry for the browser | [frame_response.py](world_model/user_interface/frame_response.py) |
| Page structure and appearance | [index.html](world_model/user_interface/static/index.html), [styles.css](world_model/user_interface/static/styles.css) |
| Source, recording, model and frame controls | [controls.js](world_model/user_interface/static/controls.js) |
| Camera image, layer toggles and top-view drawing | [scene_renderer.js](world_model/user_interface/static/scene_renderer.js) |

### Website and stored frame requests

```mermaid
sequenceDiagram
    participant App as run_website
    participant UI as WebsiteControls
    participant Browser
    participant Reader as RecordedSceneReader
    participant Queue as FrameRequests
    participant Capture as run_capture
    participant Files as RecordedScene

    App->>Reader: Configure library and nuScenes paths
    App->>Capture: Start background pipeline with Queue.sensor_frames()
    App->>UI: Connect controls to the HTTP server
    Browser->>UI: Select scene and frame 12
    UI->>Reader: Open recording or nuScenes scene
    Reader-->>UI: Selected scene and frame count
    UI->>Queue: Request frame 12 from that scene
    Queue->>Files: Read frame 12 on a worker thread
    Files-->>Queue: SensorFrame
    Queue-->>Capture: Yield SensorFrame
    Capture->>UI: Return scene and original frame
    UI-->>Browser: Send the result matching this request
    UI->>Queue: Close on server shutdown
    App->>Capture: Cancel remaining reads and join worker
```

- [RecordedSceneReader](world_model/sensors/recorded_scene_reader.py) opens a completed recording or a nuScenes scene on demand. It keeps the last recording and the nuScenes dataset available for later requests. A `RecordedScene` identifies the dataset and scene for one read, even if the user changes sources.
- [FrameRequests](world_model/user_interface/frame_requests.py) keeps one pending selection. A newer selection replaces a pending one. Each request gets its own ID so asking for frame 12 twice cannot return the first result for the second request.
- [WebsiteControls](world_model/user_interface/website_controls.py) waits for the matching result. A failed read reports an error for that request and the pipeline stays available for the next selection.
- **Timing (monotonic server clock):** *Processing* measures worker dispatch + inference + world building. *Result age at server* measures time since the result reached the website. Acquisition, queue wait, transfer, and browser rendering are excluded.
- **Web live preview:** [WebPreview](world_model/user_interface/web_preview.py) keeps only the latest complete pair. The browser polls at `FPS` (default 2 Hz) and skips unchanged frames.
- In **Live sensors**, select **Record**, then **Stop** to finish the run. The preview briefly reconnects at each transition. The recorder drains its queue before the clip appears under **Saved recordings**.
- **Local web dev reload:**
  ```sh
  python -m pip install watchfiles
  python -m watchfiles "python -m world_model" world_model
  ```

---

## Recording & Replay

```mermaid
flowchart LR
    Live[LiveCaptureSession] -. Record creates .-> Consumer[RecordingConsumer]
    Pipeline[run_capture] -. starts background task .-> Consumer
    Bus[FrameBus] -->|Ordered SensorFrame queue| Consumer
    Consumer -->|One worker write per frame| Files[Sensor files]
    Live -. Stop waits for drain .-> Finish[RecordingConsumer.finish]
    Finish -->|Publish linked tables| Library[Completed recordings]
    Files --> Library
    Library --> Reader[RecordedSceneReader]
```

[RecordingConsumer](world_model/recording/recording_consumer.py) saves each accepted frame independently of inference. It needs only the assembled frame, so the same code handles the live camera, simulated sensors and nuScenes frames in tests. The current live driver supports a webcam. Browsing nuScenes and saved recordings stays read-only.

| Sensor | What a recording contains |
| --- | --- |
| Camera | Original JPEG or PNG bytes, image dimensions and intrinsics |
| LiDAR | Sensor-space XYZ and optional intensity in nuScenes float32 binary format |
| Radar | Sensor-space XYZ and optional compensated velocity in binary PCD format. Sample metadata preserves vertical velocity when present. |

Each sample keeps its ID, reference time, calibration version and per-sensor timestamps and transforms. A timestamp distinguishes an empty scan from an absent sensor. Each sensor links to its own previous and next capture. For example, if only frames 1 and 3 contain radar, the first radar record links directly to the third frame's radar record.

The recording represents the measurements in `SensorFrame`. It excludes labels and predictions. The frame already aligns sensors to the camera-time rig, so the export uses identity vehicle poses and a blank map. Source-only fields such as LiDAR ring numbers and radar quality flags use placeholder values. Replay restores missing intensity and velocity as `None`.

On **Stop**, the session closes the source, waits for queued writes and calls `finish()`. The [recording library](world_model/recording/recording_library.py) lists a run only after the complete `v1.0-test/` directory is published. Failed or interrupted writes stay out of the library.

### Website controls

| Control | Behavior |
| --- | --- |
| **Source** | Switch between **nuScenes dataset**, **Saved recordings**, and **Live sensors** in one tab. Switching away from live closes the adapter. |
| **Recording** / **Refresh** | Pick any completed run under `RECORDINGS_ROOT`. |
| **Download (ZIP)** / **Delete** | Export a completed run (extract into a timestamped folder under `RECORDINGS_ROOT`) or permanently delete it with confirmation. |
| **Layer toggles** | Show/hide LiDAR, radar (cyan), predicted occupancy (coral/dark), ground-truth boxes (green), and predicted boxes (amber). Box toggles hide outlines only. |
| **Transport** | Slider, Previous/Next, Play/Pause. `FPS` changes playback speed while the clock tracks recorded timestamps. |

### Startup settings

Edit [world_model/config.py](world_model/config.py) and restart for persistent changes. Environment variables override machine-specific settings for the launched process.

| Setting | Default | Optional environment override |
| --- | --- | --- |
| `WEB_PORT` | `8765` | `WORLD_MODEL_PORT` |
| `NUSCENES_ROOT` | `data/nuscenes/` | `WORLD_MODEL_NUSCENES_ROOT` |
| `NUSCENES_VERSION` | `v1.0-mini` | `WORLD_MODEL_NUSCENES_VERSION` |
| `RECORDINGS_ROOT` | `recorder/` | `WORLD_MODEL_RECORDINGS_ROOT` |
| `WEIGHTS_ROOT` | `data/weights/` | `WORLD_MODEL_WEIGHTS_ROOT` |

`NUSCENES_SCENE` selects the first scene shown when you open nuScenes. `START_FRAME` sets the zero-based starting frame for the latest recording. Select a different source, scene, recording or frame in the website.

The application always starts the website. Open the base URL to see **Saved recordings**. Select **Live sensors** to open the camera, then **Record** to start saving frames. The exploration notebooks still use Matplotlib for plots.

For pipeline tests, pass an asynchronous stream of assembled frames and an isolated recording root. Only call `finish()` after capture succeeds. See [the recording tests](tests/test_recording.py) for a two-run example that opens the latest recording through the website.

```python
from world_model.pipeline.frame_pipeline import run_capture
from world_model.recording.recording_consumer import RecordingConsumer

async def record_frames(frames, recording_root):
    recorder = RecordingConsumer(recording_root)
    await run_capture(frames, recorder=recorder)
    recorder.finish()
    return recorder.output
```
