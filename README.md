# 3D World Modeling

Explore nuScenes in 3D, capture live sensor frames, or replay saved runs. Every source publishes the same **`SensorFrame`** event.

**Contents:** [Setup & Quick Start](#setup--quick-start) · [Architecture](#architecture) · [How Each Stage Works](#how-each-stage-works) · [Recording & Replay](#recording--replay)

---

## Setup & Quick Start

Use **Python 3.11** from the repository root:

```sh
python -m pip install -r requirements.txt
```

| Goal | Command |
| --- | --- |
| Open a synthetic 3D scene (no dataset or hardware) | `python -m world_model --synthetic` |
| Explore nuScenes Mini in Matplotlib | `python -m world_model --viewer --scene scene-0061` |
| Open the web viewer on a saved recording | `python -m world_model --replay --web --model none` |
| Check one live webcam frame on Thor | `python -m world_model --capture live --model none --count 1` |

### 1. Set up nuScenes Mini

1. Start JupyterLab and run the first two code cells of `notebooks/sensor_frame_exploration.ipynb` (4.17 GB download into `data/nuscenes/`, ignored by Git).
   - Manual alternative: extract [v1.0-mini.tgz](https://www.nuscenes.org/data/v1.0-mini.tgz) into `data/nuscenes/` so `maps/`, `samples/`, `sweeps/`, and `v1.0-mini/sample.json` sit directly inside it.
2. Verify the install (expects 10 scenes, including `scene-0061` with 39 frames):

```sh
python -m world_model --list-scenes
python -m world_model --viewer --scene scene-0061
```

<details>
<summary><strong>Full nuScenes dataset (optional)</strong></summary>

1. Sign in at the [nuScenes download page](https://www.nuscenes.org/download) and download **Trainval** (and optionally **Test**) metadata and sensor parts.
2. Extract everything into one folder such as `data/nuscenes-full/` so `samples/`, `sweeps/`, and `maps/` sit alongside `v1.0-trainval/` (and `v1.0-test/`).
3. Pass `--data-root` and `--version` on each run (defaults still select Mini):

```sh
python -m world_model --data-root data/nuscenes-full --version v1.0-trainval --list-scenes
python -m world_model --data-root data/nuscenes-full --version v1.0-trainval --viewer --scene scene-0061
```

Replace `v1.0-trainval` with `v1.0-test` to list Test scenes.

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

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) and keep the terminal open. For a quick live check directly on Thor:

```sh
python -m world_model --capture live --model none --count 3   # Terminal check
python -m world_model --capture live --web --model none       # Live web preview with Record and Stop
```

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
- **Manual rollback:** Stop the viewer service, move `world_model` aside, rename the printed `previous` backup folder to `world_model` at the project root, and start the service again. (To roll back a migration, stop/disable `world-model-viewer.service`, restore the backup, and re-enable/start `thor-world-dashboard.service`.)
- **Background persistence:** A system service or a user service with [systemd lingering](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html#enable-linger%20%5BUSER%E2%80%A6%5D) enabled continues running after SSH logout.

</details>

---

## Architecture

One pipeline handles every source and viewer. Dashed arrows show startup/ownership; solid arrows show data flow.

```mermaid
flowchart TB
    Main[main] -. selects model & starts UI .-> V
    Main -. starts background worker .-> C[run_capture]
    C -. starts background tasks .-> P & R & M

    subgraph Sources["Data Sources (choose one)"]
        N[nuScenes / Replay]
        L[Live camera<br/>Adesso CyberTrack H5]
    end

    N & L --> P[publish_sensor_frames]
    P -->|SensorFrame| B[FrameBus]

    B -->|Ordered queue<br/>cap: 100| R[Recorder consumer]
    R --> Out[Frame log & nuScenes export]

    B -->|Latest frame only| M[ModelConsumer.run]
    M -->|No labels, worker thread| I[ModelInference.predict]
    I -->|Predicted Scene| W[WorldBuilder.build]
    M -->|Original frame + labels| W
    W -->|Scene + SensorFrame| V[Viewer or terminal]
```

[run_capture](world_model/__main__.py) subscribes active consumers before starting the [publisher](world_model/pipeline/publisher.py). Each consumer runs as an asyncio task; [ModelConsumer](world_model/models/consumer.py) runs inference and [WorldBuilder](world_model/world/builder.py) sequentially on a worker thread, while the [recorder](world_model/recording/consumer.py) writes on its own worker call. When a finite source ends, the bus closes and capture waits for active queues to drain.

| If busy with F1 when F2 & F3 arrive | Behavior |
| --- | --- |
| **[Recorder](world_model/recording/consumer.py)** | Writes **F1, F2, F3** in order. Overflow stops capture after `100` queued frames (`DEFAULT_RECORDER_CAPACITY`). |
| **[Model consumer](world_model/models/consumer.py)** | Finishes **F1**, drops pending **F2**, and builds **F3** so radar and occupancy stay paired. |

Data source modes (`live`, `nuscenes`, `replay`) are independent of viewer implementations (`MatplotlibViewer`, `WebViewer`, or headless terminal):

| Source mode | How frames advance | Supported viewers |
| --- | --- | --- |
| `viewer` (nuScenes) | Space / Play / arrows / slider | Matplotlib or Web |
| `replay` (saved run) | Space / Play / arrows / slider (read-only) | Matplotlib or Web |
| `nuscenes` / `live` capture | Source yields automatically | Terminal (or Web preview for live) |

---

## How Each Stage Works

### Live frame assembly & geometry

```mermaid
flowchart LR
    S[Live source] -->|SensorReading| A[assemble_sensor_frames]
    A -->|Each reading| F[FrameAssembler]
    F -->|Check & copy| V[validated_snapshot]
    V -->|Valid| M[Match time & calibration<br/>50 ms window]
    V -->|Invalid| X[Report & skip]
    M -->|All active sensors ready| Out[Yield SensorFrame]
    A -. 100 ms background task .-> E[Expire readings >= 1 s old]
```

- [FrameAssembler](world_model/sensors/frame_assembly.py) keeps the latest pending reading per active sensor, validates snapshots before replacing anything, and consumes matched readings on each yielded frame.
- Live startup ([live_source.py](world_model/sensors/live_source.py)) discovers the Adesso CyberTrack H5 under `/dev/v4l/by-id`. Currently the webcam is the only active live device, so each image completes a frame with empty LiDAR/radar arrays. Intrinsics are estimated for display.
- [nuScenes](world_model/sensors/nuscenes_source.py) already supplies complete samples. Tests use [simulated readings](tests/sensor_fixtures.py).

| Shared coordinate frames (published arrays are read-only) | Example LiDAR point (m) |
| --- | --- |
| Sensor frame · `raw_lidar_points_xyz_m` | `[1, 0, 0]` |
| Vehicle rig frame ([transforms.py](world_model/geometry/transforms.py)) · `lidar_points_xyz_m` | `[1, 0, 2.1]` |

### Model inference & occupancy

```mermaid
flowchart LR
    F[SensorFrame<br/>with optional annotations] --> Strip[Copy without annotations]
    Strip --> Pred[model.predict]
    F --> Build[WorldBuilder.build]
    Pred -->|Predicted boxes / points| Build
    Build --> Scene[Scene<br/>ground_truth_boxes vs. boxes<br/>+ occupancy_grid]
```

Dataset labels go to `Scene.ground_truth_boxes` (`None` if missing/disabled, `()` if empty); model outputs go to `Scene.boxes`. Only **predicted** boxes and points fill the occupancy grid (default: `50 m` range at `0.25 m` cells, cropped in the viewer to `--max-range 45`). If inference fails or returns `None`, viewers still render raw sensors and available labels.

| `--model` option | Behavior |
| --- | --- |
| `ground_truth` *(desktop default)* | Shorthand for `--model none --annotations`. Shows dataset boxes without inference. |
| `none` | Skips inference; shows sensors only (labels off by default). |
| [`yolo_lidar`](world_model/models/yolo_depth.py) | YOLO11n projects LiDAR into each detection's center. Returns sparse measured points. |
| [`yolo_depth_baseline`](world_model/models/yolo_depth.py) | Pretrained YOLO11n and metric Depth Anything V2 place class-sized boxes from camera images. |
| [`yolo_depth`](world_model/models/yolo_depth.py) | Same camera-only pipeline with both models fine-tuned on nuScenes. |
| [`bevformer`](world_model/models/bevformer.py) | Returns rig-frame 3D boxes. Requires `BEVFORMER_BACKEND` in `__main__.py` or passing a model to `main()`. |

In the website, choose a **Model** beside **Source**. The server starts with **None**.
Its selection is shared across browser tabs and remains active when you change sources.
The server loads a model in the background while capture continues. A failed load leaves
the previous model active and shows the error next to the selector.

- **nuScenes** and **Saved recordings** rerun the current frame when the model changes.
- **Live sensors** use the new model on subsequent frames without reopening the webcam.
  The live webcam uses estimated calibration, so predicted positions are approximate.
- **Mock sensors** use synthetic camera, radar, and LiDAR readings with no hardware.
  The mock camera image is blank. Use a held-out nuScenes scene to see real detections.

The Thor deployment preserves `data/weights/` on the host. Install the weights there
before selecting a model that needs them. The pretrained depth preset can download its
depth weights on first use if Thor can reach Hugging Face.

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

Override labels independently with `--annotations` or `--no-annotations`.

<details>
<summary><strong>Test the BEVFormer model interface without weights (Thor)</strong></summary>

```python
from world_model.__main__ import main
from world_model.geometry.transforms import camera_pose_in_rig
from world_model.models import BEVFormer

def inspect_frame(frame):
    print(frame.frame_id, camera_pose_in_rig(frame).position_m)
    return []

main(["--capture", "live", "--count", "1"], model=BEVFormer(inspect_frame))
```

[ModelInference.predict](world_model/models/interface.py) returns a `Scene` with the matching frame ID or `None`. Pass `handle_scene=results.append` to `run_capture` to inspect `results[-1].occupancy_grid`.

</details>

### Viewer connection (Matplotlib & Web)

```mermaid
sequenceDiagram
    participant App as main
    participant UI as WebViewer or MatplotlibViewer
    participant Replay as ViewerPlayback
    participant Capture as run_capture

    App->>Capture: Start background worker
    App->>UI: Run on main thread
    UI->>Replay: Request frame 12
    Replay->>Capture: Yield SensorFrame 12
    Capture->>UI: receive_scene(Scene 12, SensorFrame 12, elapsed)
    UI->>UI: Render matching result
    UI-->>App: Return on close
    App->>Capture: Cancel reads & join worker
```

- Both [MatplotlibViewer](world_model/viewer/matplotlib_viewer.py) and [WebViewer](world_model/viewer/web_viewer.py) implement [Viewer](world_model/viewer/viewer_interface.py). A finite source or error calls `finish` so the browser shows stream status and the last result.
- **Timing (monotonic server clock):** *Processing* measures worker dispatch + inference + world building. *Result age at server* measures time since the result reached `WebViewer`. Acquisition, queue wait, transfer, and browser rendering are excluded.
- **Web live preview:** [WebPreview](world_model/viewer/web_preview.py) keeps only the latest complete pair, polls at `--fps` (default `2` Hz), and skips unchanged frames. Use `--count 10` to stop preview after 10 frames and keep the last preview visible.
- In **Live sensors**, select **Record**, then **Stop** to finish the run. The preview briefly reconnects at each transition. The recorder drains its queue before the clip appears under **Saved recordings**.
- **Local web dev reload:**
  ```sh
  python -m pip install watchfiles
  python -m watchfiles "python -m world_model --replay --web --model none --web-port 8768" world_model
  ```

---

## Recording & Replay

```mermaid
flowchart LR
    Src[nuScenes keyframes<br/>or live webcam PNGs] --> Rec[Recorder<br/>unannotated]
    Rec --> Dir["recorder/YYYY_MM_DD_HHMMSS/<br/>v1.0-test/ + validation.jsonl"]
    Dir --> Rep[Read-only replay<br/>--replay]
```

Each capture writes a timestamped folder (suffixes like `_1` avoid same-second collisions) and prints its replay command. The [nuScenes recorder](world_model/recording/recorder.py) copies front camera, front radar, roof LiDAR, calibration, poses, and maps while omitting annotations and intermediate sweeps. The [webcam recorder](world_model/recording/webcam_recorder.py) stores lossless PNGs with placeholder identity poses and a blank map. Only completed runs are published.

| Workflow | Command |
| --- | --- |
| Record 3 nuScenes keyframes | `python -m world_model --capture nuscenes --scene scene-0061 --count 3` |
| Record 10 live webcam frames (Thor) | `python -m world_model --capture live --record --count 10 --model none` |
| Replay latest completed run | `python -m world_model --replay` |
| Replay a specific run at frame 1 | `python -m world_model --replay recorder/2026_12_20_090405 --frame 1` |
| Replay in browser (port 8765) | `python -m world_model --replay --web --model none` |
| Use an isolated recording library | Add `--recordings-root FOLDER` to capture and replay |

### Web viewer controls

| Control | Behavior |
| --- | --- |
| **Source** | Switch between **nuScenes dataset**, **Saved recordings**, and **Live sensors** in one tab. Switching away from live closes the adapter. |
| **Recording** / **Refresh** | Pick any completed run under `recorder/` (plus any folder passed to `--replay`). |
| **Download (ZIP)** / **Delete** | Export a completed run (extract and pass to `--replay`; pauses frame requests while zipping) or permanently delete it with confirmation. |
| **Layer toggles** | Show/hide LiDAR, radar (cyan), predicted occupancy (coral/dark), ground-truth boxes (green), and predicted boxes (amber). Box toggles hide outlines only. |
| **Transport** | Slider, Previous/Next, Play/Pause. `--fps` changes playback speed while the clock tracks recorded timestamps. |

### Run defaults (IDE)

Run `python -m world_model` or launch [world_model/__main__.py](world_model/__main__.py) directly from an editor. CLI flags override defaults for a single run:

| Constant in `__main__.py` | Purpose |
| --- | --- |
| `DEFAULT_MODE` | `"viewer"` (nuScenes), `"replay"`, `"nuscenes"`, `"live"`, `"synthetic"`, or `"list-scenes"` |
| `DEFAULT_MODEL` / `DEFAULT_BUILDER` | Model preset (`"ground_truth"`, `"none"`, `"yolo_depth"`, `"bevformer"`) and occupancy grid size/cell resolution |
| `DEFAULT_RECORD_TO` | `None` creates timestamped folders under `RECORDING_ROOT` (`recorder/`); set a path for a custom export |
| `DEFAULT_REPLAY_FROM` | `RECORDING_ROOT` opens the latest completed run; append `/ "YYYY_MM_DD_HHMMSS"` to pin one |
| `DEFAULT_COUNT` | `None` reads the full nuScenes scene or runs live continuously (ignored by viewer) |
| `DEFAULT_MAX_RANGE_M` / `DEFAULT_LIDAR_STRIDE` | Display crop (`45 m`) and LiDAR sampling (`4`) applied by the builder |
