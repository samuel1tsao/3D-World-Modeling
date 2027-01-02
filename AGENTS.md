# Repository guidance

- Keep README.md current when changes affect the project's architecture, data flow, setup, or usage.
- When moving or removing components, check imports, tests, notebooks, README diagrams and this package ownership table against the resulting file layout.
- Lead architecture explanations with a compact Mermaid diagram. Show who starts each component, where data flows and which work runs in the background. Use short captions or tables for details the diagram leaves out.
- Group related behavior into cohesive modules, classes and functions. Keep sensor delivery, sensor processing and UI responsibilities easy to follow independently.
- Use consistent domain names in plans, code and diagrams. Explain non-obvious decisions and handoffs between background work and synchronous calls with short comments.
- Organize changes into small, digestible units that are easy to review. Explain the purpose and verification of each change.
- Review changes for readability, correctness, and consistency with the surrounding code before presenting them.

## Package ownership

| Under `world_model/` | Responsibility |
| --- | --- |
| `__main__.py` | Website setup, startup and shutdown |
| `config.py` | Machine settings and processing defaults |
| `sensors/` | Read sensor inputs and assemble frames |
| `adapters/` | Translate dataset formats and sensor frames |
| `pipeline/` | Publish frames and deliver them to subscribers |
| `recording/` | Write logs and recordings, locate completed runs |
| `world/` | Turn incoming frames into scene updates |
| `geometry/` | Define scene objects and spatial transforms |
| `models/` | Run inference and produce predictions |
| `user_interface/` | Serve the website, handle controls and draw scenes in the browser |

Matplotlib plots for exploration live outside the application in `notebooks/plot_sensor_scene.py`.

## Recording and viewer contracts

- Record only assembled `SensorFrame` data. Use the nuScenes dataset structure
  accepted by the existing reader.
- Automated tests simulate sensor delivery. Live capture reads discovered
  hardware. Replay is read-only and must never create a recording.
- Keep recording independent of visualization and inference. Capture must
  work without a viewer.
- Treat live and replay as data source modes. The website is the only
  interactive viewer. Keep `run_capture` usable independently in pipeline tests.

## Development workflow

- Keep `world_model/__main__.py` runnable directly from an IDE. Group editable
  defaults in `world_model/config.py`. Verify environment overrides for one run.
- Make the active mode, input and output paths clear. Keep README setup
  instructions usable from a fresh checkout, including how to obtain sample
  nuScenes data and run a minimal example.
- For capture, recording or replay changes, use an isolated recording root.
  Run nuScenes capture twice through `run_capture`. Verify two distinct
  completed runs. Launch the website without arguments, confirm it opens the latest run
  and check that replay creates no recording. Keep personal defaults intact.

## Architecture checks

- Compare function signatures and dependency ownership with the README diagrams.
  Keep recorder and model setup out of the viewer and playback controls.
- Verify that creating the viewer starts no consumers, capture runs without a
  viewer, and recording and world updates work with inference disabled.
- Stall one consumer in a test and verify the others keep processing frames.
  Check that each queue follows its documented overflow policy.

## Self-explanatory code

- Name functions and parameters for their domain role. Annotate inputs and
  outputs, especially asynchronous streams, so readers can see the data flow.
- Prefer straightforward control flow and named operations that reveal what
  happens and when. Use comments for decisions the code cannot express clearly.
- Give each module a clear responsibility. Make its inputs, outputs and calls
  to other components discoverable from its public functions and types.
- Before finishing, trace one concrete input through the main functions.
  Check what waits, changes and returns. Simplify code that needs extensive
  comments to explain its basic operation.
