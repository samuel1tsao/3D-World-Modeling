# Repository guidance

- Keep README.md current when changes affect the project's architecture, data flow, setup, or usage.
- Group related behavior into cohesive modules, classes and functions. Keep sensor delivery, sensor processing and UI responsibilities easy to follow independently.
- Use consistent domain names in plans, code and diagrams. Explain non-obvious decisions and handoffs between background work and synchronous calls with short comments.
- Organize changes into small, digestible units that are easy to review. Explain the purpose and verification of each change.
- Review changes for readability, correctness, and consistency with the surrounding code before presenting them.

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
