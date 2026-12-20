# Repository guidance

- Keep README.md current when changes affect the project's architecture, data flow, setup, or usage.
- Lead architecture explanations with a compact Mermaid diagram. Show who starts each component, where data flows and which work runs in the background. Use short captions or tables for details the diagram leaves out.
- Group related behavior into cohesive modules, classes and functions. Keep sensor delivery, sensor processing and UI responsibilities easy to follow independently.
- Use consistent domain names in plans, code and diagrams. Explain non-obvious decisions and handoffs between background work and synchronous calls with short comments.
- Organize changes into small, digestible units that are easy to review. Explain the purpose and verification of each change.
- Review changes for readability, correctness, and consistency with the surrounding code before presenting them.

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
